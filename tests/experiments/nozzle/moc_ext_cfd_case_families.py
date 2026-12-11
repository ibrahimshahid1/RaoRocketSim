"""Revision-2 CFD case families (work package B1), built on the E13 writer (template version 2 since the
opus_c_fix CFD0 failure fixes: directionMixed inlet U, maxCo 0.2, Q1D initial fields, per-step monitors).

Families: nozzleB_fullconv, nozzleB_matched (supersonic inflow plane from a moc_inflow_plane.v1 file),
top_fullconv, top_matched (only with a TOP plane file of status PASS), janaf_fullconv (NASA-7 frozen set,
else UNAVAILABLE with a documented input slot) and kl_throat.  Geometry-consistent levels L1-L3 (L4 for
nozzleB_matched), a fixed-polyline sensitivity family and a 0.2 deg wedge case at L3.

Write-only: never runs OpenFOAM or any other process.  Runtime compatibility of every case is PENDING the
user's CFD0 dry run (D1, D12).

.venv-jax/bin/python tests/experiments/nozzle/moc_ext_cfd_case_families.py [--nozzleB-plane auto|synthetic|PATH]
    [--nasa7-json PATH]
"""
from __future__ import annotations

from lrekit.paths import repository_root as _repository_root

import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import shutil
import signal
import sys
import time

import numpy as np

ROOT = str(_repository_root())
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tests.experiments.nozzle import moc_ext_e13_write_shockfluid_case as E13  # noqa: E402

PKG = E13.PKG_DIR
OUT_DEFAULT = os.path.join(PKG, "cases")
INPUTS = os.path.join(PKG, "inputs")
B3_D6_DIR = os.path.join(E13.PLAN, "rev2", "opus_b_B3", "r2_d6")
PLANE_SCHEMA = "raosim.moc_ext.moc_inflow_plane.v1"
NASA7_SCHEMA = "raosim.moc_ext.nasa7_frozen_set.v1"
FAMILIES = ("nozzleB_fullconv", "nozzleB_matched", "top_fullconv", "top_matched", "janaf_fullconv", "kl_throat")
# Opt-in families (--families): not part of the recorded B1 case set.
OPTIONAL_FAMILIES = ("rao_fullconv", "rao_eng13_fullconv")
BASE_LEVEL = dict(turn_limit_deg=0.125, coarse_dx_rt=0.01, coarse_nr=32)
PLANE_ARRAYS = ("r_over_rt", "M", "theta_rad", "p_over_p0", "T_over_T0", "u_over_a0", "v_over_a0", "rho_over_rho0")
TOP_E10 = dict(Rt=0.02, epsilon=10.0, length_pct=80.0, gamma=1.2, theta_n_deg=None, theta_e_deg=None)
TOP_E10_SOURCE = "tests/experiments/nozzle/moc_ext_e10_top_fold_envelope.py:39 (RT, EPS, GAMMA, LPCT) and :57-58"
# Rao/BVP bell at the TOP E10 conditions (IBR-41 follow-up): same eps, length, gamma and KL throat radii, so the
# CFD comparison with top_fullconv isolates the bell contour.  Solver settings follow the Nozzle-B reference
# profile (tests/experiments/nozzle/audit_moc_reference_profile.py, fine=True) with a larger optimizer budget.
# Length: bell_nozzle_contour measures length_pct against the SP-125 Eq. 4-7 rounded-throat 15 deg cone, while
# solve_rao_bvp uses the sharp-corner cone (Re - Rt)/tan 15 deg; RAO_E10 length_pct is rescaled so both bells end
# at the same x (6.496 R_t; unscaled the Rao bell would be 0.62 % shorter).
def _rao_e10_length_pct():
    from lrekit.components.nozzle.geometry import _full_cone_length
    rounded = _full_cone_length(1.0, TOP_E10["epsilon"], 0.382)
    sharp = (math.sqrt(TOP_E10["epsilon"]) - 1.0) / math.tan(math.radians(15.0))
    return TOP_E10["length_pct"] * rounded / sharp


RAO_E10 = dict(Rt=1.0, epsilon=TOP_E10["epsilon"], gamma=TOP_E10["gamma"], pa_over_p0=0.0,
               length_pct=_rao_e10_length_pct(), n_control=24, n_kernel=32, kernel_dtheta_limit_deg=0.125,
               max_nfev=4000, residual_tol=0.005, evaluate_moc=True, wall_method="bde", solver_backend="numpy",
               exact_d_attachment=True, physics_weight=1.0, throat_upstream_radius_factor=1.5,
               throat_downstream_radius_factor=0.382)
# Rao/BVP bell for the 13 kN LOX/RP-1 sea-level reference engine (IBR-41 follow-up), solved on the JAX backend.
# Operating point from examples/cli/test_13kn_rao_bvp_flowfield.args (Pc 3 MPa, matched expansion eps 4.524,
# pa/p0 0.033775, 80 % length, contraction ratio 3.0, Ru 1.5 R_t) and gamma 1.24 from the LOX/RP-1 propellant table
# (src/lrekit/thermochemistry/propellants.py).  length_pct is the runner's value (solve_rao_bvp's sharp-corner cone;
# no TOP bell to match here).  Solver settings are the RAO_E10 reference profile: the runner's own settings
# (runner.py _solve_contour: n_kernel 24, kernel_dtheta_limit 0.25, no exact-D attachment) fail the MOC promotion
# gate at this point (wall export endpoint mismatch, BDE topology audit), so they cannot feed a CFD case.
ENG13_SOURCE = ("examples/cli/test_13kn_rao_bvp_flowfield.args (operating point); "
                "src/lrekit/thermochemistry/propellants.py LOX/RP-1 (gamma 1.24)")
ENG13_CONTRACTION_RATIO = 3.0
RAO_ENG13 = dict(RAO_E10, epsilon=4.524, gamma=1.24, pa_over_p0=0.033775, length_pct=80.0, solver_backend="jax")
KL_VARIANTS = (("R1p5_g1p23", 1.5, 1.23), ("R0p625_g1p4", 0.625, 1.4))
KL_GEOMETRY = dict(convergent_half_angle_deg=45.0, contraction_ratio=2.5, divergent_half_angle_deg=15.0,
                   exit_area_ratio=2.0, basis=("symmetric circular-arc throat R_u = R_d = R; 45 deg cone, contraction "
                                               "2.5 (repository convention); the 15 deg conical extension to A/A* = 2 "
                                               "is a project choice for a supersonic outlet, not from a source"))
KL_SENSITIVITIES = (("S_conv30", dict(convergent_half_angle_deg=30.0)), ("S_cr4p0", dict(contraction_ratio=4.0)))
MANUFACTURED_CP = dict(T_nodes_k=(200.0, 500.0, 1000.0, 2000.0, 3000.0, 3800.0),
                       cp_J_per_kgK=(1250.0, 1375.0, 1510.0, 1770.0, 1990.0, 2130.0), mol_weight_kg_per_kmol=22.0,
                       source="tests/experiments/nozzle/moc_ext_e03_local_gamma.py:46-48 (MW, T_NODES, CP_A); "
                              "manufactured, not a propellant")
LREKIT_FROZEN_TABLE_EVIDENCE = [
    "src/lrekit/data/cea_tables/catalog_v1.json and *_frozen_v1.npz: chamber grids (Pc_grid, OF_grid) of gamma, Tc and "
    "R_gas only; no cp(T) at fixed composition",
    "src/lrekit/thermochemistry/frozen_flow.py:168 FrozenIdealGasTable and :915 load_frozen_gas_table take an "
    "externally generated cp(T) JSON; lrekit has no generator for it",
    "src/lrekit/thermochemistry/cea.py:409-410: 'constant-gamma frozen-composition approximation, not a "
    "station-resolved CEA frozen-performance expansion'",
    "no species thermodynamic database in src/lrekit (search for nasa7, nasa9, janaf, thermo.inp: no match)"]
NASA7_INPUT_SLOT = dict(
    cli="--nasa7-json PATH", schema=NASA7_SCHEMA,
    required_keys=["schema", "label", "basis", "molWeight_kg_per_kmol", "Tlow", "Tcommon", "Thigh", "low", "high",
                   "source"],
    optional_keys=["fit_report", "mixture", "frozen_table_sha256"],
    coefficient_basis=("NASA-7 cp/R polynomials a0..a4, a5 (enthalpy constant, K), a6 (entropy constant); "
                       "OpenFOAM multiplies all seven by R (janafThermo.C:76-77); T < Tcommon uses the low set"),
    basis_values=["lrekit_frozen_table_fit", "external", "manufactured_probe"],
    note="T0 and T1b must share this hashed set (revision_spec CFD1c)")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _rel(path):
    return os.path.relpath(os.path.abspath(path), ROOT)


# --------------------------------------------------------------------------- level sequences
def geometry_consistent_levels(base=BASE_LEVEL, include_l4=False):
    names = ("L1", "L2", "L3") + (("L4",) if include_l4 else ())
    return [dict(level=n, case_suffix=n, turn_limit_deg=base["turn_limit_deg"] / 2 ** i,
                 coarse_dx_rt=base["coarse_dx_rt"] / 2 ** i, nr=base["coarse_nr"] * 2 ** i, axial_cells_per_block=1,
                 geometry_consistent=True, wedge_total_deg=E13.DEFAULTS["wedge_total_deg"], factor=2 ** i,
                 role="GCI level (geometry-consistent: turn limit and coarse dx halved, nr doubled)")
            for i, n in enumerate(names)]


def fixed_polyline_levels(base=BASE_LEVEL):
    return [dict(level=f"FP_L{i + 1}", case_suffix=f"FP_L{i + 1}", turn_limit_deg=base["turn_limit_deg"],
                 coarse_dx_rt=base["coarse_dx_rt"], nr=base["coarse_nr"] * 2 ** i, axial_cells_per_block=2 ** i,
                 geometry_consistent=False, wedge_total_deg=E13.DEFAULTS["wedge_total_deg"], factor=2 ** i,
                 role="fixed-polyline sensitivity (L1 polyline subdivided; report-only, never in the band)")
            for i in (1, 2)]


def wedge_level(base=BASE_LEVEL):
    lv = dict(geometry_consistent_levels(base)[2])
    lv.update(case_suffix="L3_wedge0p2", wedge_total_deg=0.2, role="wedge-angle sensitivity at L3 (report-only)")
    return lv


# --------------------------------------------------------------------------- contours
def contour_sha256(x, r, labels, throat_index):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(r, dtype="<f8").tobytes())
    h.update("\n".join(labels).encode())
    h.update(str(throat_index).encode())
    return h.hexdigest()


def _graph_section(name, xs, rs):
    from scipy.interpolate import PchipInterpolator
    pch = PchipInterpolator(np.asarray(xs, float), np.asarray(rs, float), extrapolate=False)

    def fn(x, pch=pch):
        return x, pch(x)

    def dr(x, pch=pch):
        return pch(x, 1)
    return (name, fn, float(xs[0]), float(xs[-1]), None, None, dr)


def contour_from_arrays(x, r, labels, throat_index, source=None, tol=1e-12):
    """Generic contour: PCHIP r(x) per labelled section, normalised by the throat radius and shifted so the throat
    point is x = 0.  Junction points are shared; the throat must be a section junction."""
    x, r = np.asarray(x, float), np.asarray(r, float)
    labels = [str(s) for s in labels]
    if not (len(x) == len(r) == len(labels)) or len(x) < 3:
        raise ValueError("contour arrays must have equal length >= 3")
    rt, x0 = float(r[throat_index]), float(x[throat_index])
    xs, rs = (x - x0) / rt, r / rt
    runs, i0 = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[i0]:
            runs.append([labels[i0], i0, i])
            i0 = i
    for k in range(1, len(runs)):
        if runs[k][1] == throat_index:
            runs[k - 1][2] = throat_index + 1
    sections, prev = [], None
    for name, a, b in runs:
        px, pr = list(xs[a:b]), list(rs[a:b])
        if prev is not None:
            px.insert(0, prev[0])
            pr.insert(0, prev[1])
        kx, kr = [px[0]], [pr[0]]
        for xi, ri in zip(px[1:], pr[1:]):
            if math.hypot(xi - kx[-1], ri - kr[-1]) > tol:
                kx.append(xi)
                kr.append(ri)
        if len(kx) < 2 or np.any(np.diff(kx) <= 0):
            raise ValueError(f"section {name!r} needs >= 2 points with strictly increasing x")
        if prev is not None:
            kx[0], kr[0] = prev
        sections.append(_graph_section(name, kx, kr))
        prev = (kx[-1], kr[-1])
    throat_section = next((k for k, s in enumerate(sections) if k > 0 and abs(s[2]) <= tol
                           and abs(float(s[1](np.array([s[2]]))[1][0]) - 1.0) <= tol), None)
    if throat_section is None:
        raise ValueError("the throat point must be a section junction")
    return dict(sections=sections, throat_section=throat_section, rt_input=rt, x_shift_input=x0,
                sha256=contour_sha256(x, r, labels, throat_index), n_points=int(len(x)),
                section_names=[s[0] for s in sections], source=source or dict(kind="arrays"))


def write_contour_csv(path, x, r, labels, throat_index):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["x_m", "r_m", "section", "throat"])
    for i, (xi, ri, si) in enumerate(zip(x, r, labels)):
        w.writerow([repr(float(xi)), repr(float(ri)), si, int(i == throat_index)])
    data = buf.getvalue().encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return _sha(data)


def contour_from_csv(path, throat_index=None):
    raw = open(path, "rb").read()
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    x = [float(rw["x_m"]) for rw in rows]
    r = [float(rw["r_m"]) for rw in rows]
    labels = [rw["section"] for rw in rows]
    if throat_index is None:
        flagged = [i for i, rw in enumerate(rows) if int(rw.get("throat") or 0) == 1]
        if len(flagged) != 1:
            raise ValueError("contour CSV needs exactly one throat row or a throat_index argument")
        throat_index = flagged[0]
    return contour_from_arrays(x, r, labels, throat_index,
                               source=dict(kind="csv", path=_rel(path), sha256=_sha(raw)))


def clip_contour(contour, x_start):
    """Contour from x_start (Rt units, downstream of the throat) to the exit; no throat in the domain."""
    secs = contour["sections"]
    k = next((i for i, s in enumerate(secs) if s[2] <= x_start < s[3]), None)
    if k is None or (contour["throat_section"] is not None and k < contour["throat_section"]):
        raise ValueError("x_start must lie downstream of the throat inside the contour")
    s = secs[k]
    new = [(s[0], s[1], float(x_start), s[3], s[4], s[5], s[6])] + list(secs[k + 1:])
    return dict(contour, sections=new, throat_section=None, x_start=float(x_start),
                section_names=[q[0] for q in new])


def build_wall_generic(contour, p, ds=2.0e-5):
    """Wall polyline from a generic contour with the E13 station rule (unchanged)."""
    sections = contour["sections"]
    samples = E13.sample_sections(sections, ds)
    i_throat = None
    if contour["throat_section"] is not None:
        i_throat = int(np.nonzero(samples[2] == contour["throat_section"])[0][0]) - 1
        if abs(samples[4][i_throat]) > 1e-12 or abs(samples[5][i_throat] - 1.0) > 1e-12:
            raise RuntimeError("throat sample not found")
    st = E13.stations_from_samples(samples, sections, p, 1.0, i_throat)
    X = np.array([s[0] for s in st])
    R = np.array([s[1] for s in st])
    sec = [s[2] for s in st]
    if np.any(np.diff(X) <= 0):
        raise RuntimeError("non-monotone stations")
    diag = E13.polyline_diag(X, R, sec, p, 1.0, contour["section_names"])
    diag.update(polygon_vs_contour_max_dev_rt=E13.polyline_deviation(X, R, samples[4], samples[5]),
                contour_sha256=contour["sha256"], contour_source=contour["source"], sample_ds_rt=ds,
                x_start_over_rt=contour.get("x_start"),
                construction="PCHIP r(x) per labelled contour section (generic contour builder), E13 station rule")
    return X * p["rt_m"], R * p["rt_m"], sec, diag


def top_contour_arrays(cr=2.5):
    """E10 TOP bell (bell_nozzle_contour, read-only call) with a 45 deg cone from contraction ratio cr prepended."""
    from lrekit.components.nozzle.geometry import bell_nozzle_contour
    c = bell_nozzle_contour(**TOP_E10)
    rt = TOP_E10["Rt"]
    xc, yc = np.asarray(c["x_conv"]), np.asarray(c["y_conv"])
    a = math.radians(c["throat_geometry"]["convergent_half_angle_deg"])
    rc = rt * math.sqrt(cr)
    x_in = xc[0] - (rc - yc[0]) / math.tan(a)
    parts = [("cone", np.array([x_in, xc[0]]), np.array([rc, yc[0]])), ("upstream_arc", xc, yc),
             ("downstream_arc", np.asarray(c["x_throat"]), np.asarray(c["y_throat"])),
             ("bell", np.asarray(c["x_bell"]), np.asarray(c["y_bell"]))]
    x = np.concatenate([q[1] for q in parts])
    r = np.concatenate([q[2] for q in parts])
    labels = sum(([q[0]] * len(q[1]) for q in parts), [])
    throat = 2 + len(xc) - 1
    meta = dict(call="lrekit.components.nozzle.geometry.bell_nozzle_contour", kwargs=TOP_E10, config_source=TOP_E10_SOURCE,
                theta_n_deg=c["theta_n"], theta_e_deg=c["theta_e"], Ru_m=c["Ru"], Rd_m=c["Rd"], Re_m=c["Re"],
                Ln_m=c["Ln"], method=c["method"], ideal_exit_Mach=c["ideal_exit_Mach"],
                convergent_half_angle_deg=c["throat_geometry"]["convergent_half_angle_deg"], contraction_ratio=cr,
                cone_note="45 deg cone from contraction ratio 2.5 prepended (repository convention, as Nozzle-B)",
                call_arrays_sha256=contour_sha256(np.asarray(c["x"]), np.asarray(c["y"]), ["x"] * len(c["x"]), None))
    return x, r, labels, throat, meta


def _rao_bvp_bell(config, name, n_arc=400, n_bell=4000):
    """Solve the Rao BVP at R_t = 1 and build the divergent wall: the exact R_d arc to the kernel's arc end B,
    then a C1 cubic Hermite through B and the BDE wall nodes with slope tan(theta_MOC).  Raises unless the solve
    converged and passed every promotion gate."""
    from scipy.interpolate import CubicHermiteSpline
    from lrekit.components.nozzle.solvers.variational import RaoSolverConfig, solve_rao_bvp
    cfg = RaoSolverConfig(**config)
    sol = solve_rao_bvp(cfg)
    diag = sol.construction_diagnostics
    promo = diag["gate_report"]["promotion"]
    gates = {k: bool(promo[k]) for k in ("bvp_passes", "moc_passes", "valid_region_passes", "thrust_passes")}
    if not (sol.converged and all(gates.values())):
        raise RuntimeError(f"Rao BVP at {name} did not pass its gates: {gates}")
    kernel = diag["bde_artifacts"]["kernel"]
    bde = [(float(n.x), float(n.r), float(n.theta)) for n in diag["bde_artifacts"]["bde_region"].wall_contour]
    Rd, thB = config["throat_downstream_radius_factor"], float(kernel.theta_B)
    t = np.linspace(0.0, thB, n_arc)
    xa, ra = Rd * np.sin(t), 1.0 + Rd * (1.0 - np.cos(t))
    nodes = np.array([(xa[-1], ra[-1], thB)] + bde)
    if np.any(np.diff(nodes[:, 0]) <= 0):
        raise RuntimeError("Rao wall nodes are not strictly increasing in x")
    herm = CubicHermiteSpline(nodes[:, 0], nodes[:, 1], np.tan(nodes[:, 2]))
    xb = np.linspace(nodes[0, 0], nodes[-1, 0], n_bell)
    rb = herm(xb)
    chord = np.degrees(np.arctan2(np.diff(nodes[:, 1]), np.diff(nodes[:, 0])))
    mean_node = np.degrees(0.5 * (nodes[1:, 2] + nodes[:-1, 2]))
    return dict(cfg=cfg, sol=sol, gates=gates, nodes=nodes, thB=thB, Rd=Rd, xa=xa, ra=ra, xb=xb, rb=rb, bde=bde,
                chord=chord, mean_node=mean_node)


def rao_contour_arrays(cr=2.5, n_arc=400, n_bell=4000):
    """Rao/BVP bell (solve_rao_bvp at RAO_E10) with the TOP convergent side (45 deg cone from contraction ratio cr
    and the R_u = 1.5 R_t upstream arc) prepended, in the TOP call's units (R_t 0.02 m).

    Downstream of the throat: the exact R_d circular arc up to the kernel's arc end B, then a C1 cubic Hermite
    through B and the BDE wall nodes with the MOC flow angle as the slope at every node.  The solution must
    pass every promotion gate."""
    from dataclasses import asdict
    from lrekit.components.nozzle.geometry import bell_nozzle_contour
    b = _rao_bvp_bell(RAO_E10, "RAO_E10", n_arc, n_bell)
    cfg, sol, gates, nodes, thB, Rd = b["cfg"], b["sol"], b["gates"], b["nodes"], b["thB"], b["Rd"]
    xa, ra, xb, rb, bde, chord, mean_node = b["xa"], b["ra"], b["xb"], b["rb"], b["bde"], b["chord"], b["mean_node"]
    top = bell_nozzle_contour(**TOP_E10)
    rt = TOP_E10["Rt"]
    xc, yc = np.asarray(top["x_conv"]), np.asarray(top["y_conv"])
    if abs(top["Ru"] / rt - RAO_E10["throat_upstream_radius_factor"]) > 1e-12:
        raise RuntimeError("TOP upstream arc radius differs from RAO_E10")
    a = math.radians(top["throat_geometry"]["convergent_half_angle_deg"])
    rc = rt * math.sqrt(cr)
    x_in = xc[0] - (rc - yc[0]) / math.tan(a)
    parts = [("cone", np.array([x_in, xc[0]]), np.array([rc, yc[0]])), ("upstream_arc", xc, yc),
             ("downstream_arc", rt * xa, rt * ra), ("bell", rt * xb, rt * rb)]
    x = np.concatenate([q[1] for q in parts])
    r = np.concatenate([q[2] for q in parts])
    labels = sum(([q[0]] * len(q[1]) for q in parts), [])
    throat = 2 + len(xc) - 1
    meta = dict(call="lrekit.components.nozzle.solvers.variational.solve_rao_bvp",
                config={k: v for k, v in asdict(cfg).items() if k in RAO_E10}, reliability=sol.reliability.value,
                gates=gates, max_scaled_residual=float(sol.residuals.max_scaled),
                length_residual_rel=float(sol.residuals.length_residual_rel),
                theta_n_deg=math.degrees(sol.theta_N), theta_b_deg=math.degrees(thB),
                theta_e_deg=math.degrees(sol.theta_E), theta_wall_max_deg=float(np.degrees(nodes[:, 2]).max()),
                cf_moc=float(sol.thrust_coefficient), Ru_m=top["Ru"], Rd_m=Rd * rt, Re_m=float(nodes[-1, 1]) * rt,
                Ln_m=float(nodes[-1, 0]) * rt, n_bde_wall_nodes=len(bde),
                length_note=("length_pct rescaled to the SP-125 rounded-throat cone so the bell ends where the TOP "
                             "bell does"), top_Ln_m=float(top["Ln"]),
                node_chord_vs_mean_angle_max_deg=float(np.abs(chord - mean_node).max()),
                bell_interpolation="cubic Hermite through B and the BDE wall nodes, slope tan(theta_MOC)",
                wall_nodes_over_rt=nodes.tolist(),
                convergent_half_angle_deg=top["throat_geometry"]["convergent_half_angle_deg"], contraction_ratio=cr,
                convergent_source="bell_nozzle_contour(**TOP_E10) x_conv/y_conv: identical to top_fullconv",
                cone_note="45 deg cone from contraction ratio 2.5 prepended (repository convention, as Nozzle-B)",
                scale_note="solved at R_t = 1 and scaled to the TOP call's R_t 0.02 m")
    return x, r, labels, throat, meta


def convergent_arc(rt, ru_factor, convergent_half_angle_deg=45.0, n_pts=200):
    """The upstream throat arc exactly as bell_nozzle_contour builds it (geometry.py, x_conv/y_conv; throat at x = 0),
    without the TOP chart lookup, which is limited to eps 5-50."""
    Ru = ru_factor * rt
    t = np.linspace(-(math.pi / 2.0 + math.radians(convergent_half_angle_deg)), -math.pi / 2.0, n_pts)
    return 0.0 + Ru * np.cos(t), (rt + Ru) + Ru * np.sin(t)


def rao_eng13_contour_arrays(cr=ENG13_CONTRACTION_RATIO, rt=0.02, n_arc=400, n_bell=4000):
    """Rao/BVP bell for the 13 kN sea-level reference engine (RAO_ENG13, JAX backend) with a 45 deg cone from
    contraction ratio cr and the R_u = 1.5 R_t upstream arc prepended, at mesh scale R_t = rt (inviscid and
    constant-gamma, so every nondimensional result is independent of rt)."""
    from dataclasses import asdict
    b = _rao_bvp_bell(RAO_ENG13, "RAO_ENG13", n_arc, n_bell)
    cfg, sol, nodes, thB, Rd = b["cfg"], b["sol"], b["nodes"], b["thB"], b["Rd"]
    half = 45.0
    xc, yc = convergent_arc(rt, RAO_ENG13["throat_upstream_radius_factor"], half)
    a = math.radians(half)
    rc = rt * math.sqrt(cr)
    x_in = xc[0] - (rc - yc[0]) / math.tan(a)
    parts = [("cone", np.array([x_in, xc[0]]), np.array([rc, yc[0]])), ("upstream_arc", xc, yc),
             ("downstream_arc", rt * b["xa"], rt * b["ra"]), ("bell", rt * b["xb"], rt * b["rb"])]
    x = np.concatenate([q[1] for q in parts])
    r = np.concatenate([q[2] for q in parts])
    labels = sum(([q[0]] * len(q[1]) for q in parts), [])
    throat = 2 + len(xc) - 1
    meta = dict(call="lrekit.components.nozzle.solvers.variational.solve_rao_bvp",
                config={k: v for k, v in asdict(cfg).items() if k in RAO_ENG13}, config_source=ENG13_SOURCE,
                reliability=sol.reliability.value, gates=b["gates"], max_scaled_residual=float(sol.residuals.max_scaled),
                length_residual_rel=float(sol.residuals.length_residual_rel),
                theta_n_deg=math.degrees(sol.theta_N), theta_b_deg=math.degrees(thB),
                theta_e_deg=math.degrees(sol.theta_E), theta_wall_max_deg=float(np.degrees(nodes[:, 2]).max()),
                cf_moc=float(sol.thrust_coefficient), pa_over_p0=RAO_ENG13["pa_over_p0"],
                Ru_m=RAO_ENG13["throat_upstream_radius_factor"] * rt, Rd_m=Rd * rt, Re_m=float(nodes[-1, 1]) * rt,
                Ln_m=float(nodes[-1, 0]) * rt, n_bde_wall_nodes=len(b["bde"]),
                node_chord_vs_mean_angle_max_deg=float(np.abs(b["chord"] - b["mean_node"]).max()),
                bell_interpolation="cubic Hermite through B and the BDE wall nodes, slope tan(theta_MOC)",
                wall_nodes_over_rt=nodes.tolist(), convergent_half_angle_deg=half, contraction_ratio=cr,
                convergent_source="convergent_arc(): bell_nozzle_contour's x_conv/y_conv construction",
                cone_note=f"45 deg cone from contraction ratio {cr} prepended (repository convention, as Nozzle-B)",
                scale_note=(f"solved at R_t = 1 and scaled to R_t {rt} m; the sized engine throat differs only in "
                            "scale (inviscid, constant gamma)"))
    return x, r, labels, throat, meta


def kl_contour_arrays(R, convergent_half_angle_deg=45.0, contraction_ratio=2.5, divergent_half_angle_deg=15.0,
                      exit_area_ratio=2.0, n_arc=4001):
    """Symmetric circular-arc throat (R_u = R_d = R, units of R_t): cone, upstream arc, downstream arc, cone."""
    a, b = math.radians(convergent_half_angle_deg), math.radians(divergent_half_angle_deg)
    rc = math.sqrt(contraction_ratio)
    xa, ra = -R * math.sin(a), 1.0 + R * (1.0 - math.cos(a))
    if rc <= ra:
        raise ValueError("contraction ratio too small for the convergent arc")
    x_in = xa - (rc - ra) / math.tan(a)
    pu = np.linspace(-a, 0.0, n_arc)
    pd = np.linspace(0.0, b, n_arc)
    xb, rb = R * math.sin(b), 1.0 + R * (1.0 - math.cos(b))
    re_ = math.sqrt(exit_area_ratio)
    if re_ <= rb:
        raise ValueError("exit area ratio too small for the downstream arc")
    parts = [("cone", np.array([x_in, xa]), np.array([rc, ra])),
             ("upstream_arc", R * np.sin(pu), 1.0 + R * (1.0 - np.cos(pu))),
             ("downstream_arc", R * np.sin(pd), 1.0 + R * (1.0 - np.cos(pd))),
             ("divergent_cone", np.array([xb, xb + (re_ - rb) / math.tan(b)]), np.array([rb, re_]))]
    x = np.concatenate([q[1] for q in parts])
    r = np.concatenate([q[2] for q in parts])
    labels = sum(([q[0]] * len(q[1]) for q in parts), [])
    return x, r, labels, 2 + n_arc - 1


# --------------------------------------------------------------------------- inflow plane
def load_inflow_plane(path, allow_synthetic=False, require_selected=True, case=None):
    raw = open(path, "rb").read()
    d = json.loads(raw)
    bad = []
    if d.get("schema") != PLANE_SCHEMA:
        bad.append("schema")
    if d.get("status") != "PASS":
        bad.append(f"status {d.get('status')!r}")
    if require_selected and d.get("selected_for_cfd1a") is not True:
        bad.append("selected_for_cfd1a is not true")
    if d.get("synthetic") and not allow_synthetic:
        bad.append("synthetic file not allowed")
    if case is not None and d.get("case") != case:
        bad.append(f"case {d.get('case')!r}")
    npz_sha = None
    if not all(k in d for k in PLANE_ARRAYS):
        npz = os.path.splitext(path)[0] + ".npz"
        if os.path.exists(npz):
            with np.load(npz, allow_pickle=False) as z:
                for k in PLANE_ARRAYS:
                    if k in z.files:
                        d[k] = z[k].tolist()
            npz_sha = E13.sha256_file(npz)
    missing = [k for k in PLANE_ARRAYS if k not in d]
    if missing:
        bad.append(f"missing arrays {missing}")
    else:
        n = {len(d[k]) for k in PLANE_ARRAYS}
        r = np.asarray(d["r_over_rt"], float)
        if len(n) != 1 or r.size < 2:
            bad.append("array lengths")
        elif r[0] != 0.0 or np.any(np.diff(r) <= 0):
            bad.append("r_over_rt must start at 0 and increase")
    if bad:
        raise ValueError(f"inflow plane {path}: " + "; ".join(bad))
    return dict(d, path=_rel(path), sha256=_sha(raw), npz_sha256=npz_sha)


def synthetic_inflow_plane(case, x_s_over_rt, r_wall_over_rt, theta_wall_rad, gamma, profile="nonuniform", n=2001):
    """Synthetic moc_inflow_plane.v1 content (labelled synthetic; never CFD1a-eligible)."""
    g = float(gamma)
    r = np.linspace(0.0, r_wall_over_rt, n)
    r[-1] = r_wall_over_rt
    M0 = E13.mach_from_area_ratio(r_wall_over_rt ** 2, g, supersonic=True)
    if profile == "uniform":
        M, th = np.full(n, M0), np.zeros(n)
    else:
        M, th = M0 * (1.0 + 0.03 * (r / r_wall_over_rt) ** 2), theta_wall_rad * (r / r_wall_over_rt)
    T = 1.0 / (1.0 + 0.5 * (g - 1.0) * M * M)
    p = T ** (g / (g - 1.0))
    a = np.sqrt(T)
    u, v = M * a * np.cos(th), M * a * np.sin(th)
    rho = p / T
    margin = 90.0 - np.degrees(np.abs(th)) - np.degrees(np.arcsin(1.0 / M))
    gstar = (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    f = rho * u * r
    mdot = float(np.sum(np.diff(r) * (f[1:] + f[:-1])))
    return dict(schema=PLANE_SCHEMA, case=case, status="PASS", synthetic=True, selected_for_cfd1a=True,
                source=dict(kind="synthetic", generator="moc_ext_cfd_case_families.synthetic_inflow_plane",
                            profile=profile, rule=("M = M_1D(A/A*) (1 + 0.03 (r/r_w)^2), theta = theta_w r/r_w"
                                                   if profile != "uniform" else "uniform M_1D(A/A*), theta 0"),
                            note="synthetic test data; replaced by the B3 R2-D6 L* file for CFD1a"),
                gamma=g, x_s_over_rt=float(x_s_over_rt), r_over_rt=r.tolist(), M=M.tolist(), theta_rad=th.tolist(),
                p_over_p0=p.tolist(), T_over_T0=T.tolist(), u_over_a0=u.tolist(), v_over_a0=v.tolist(),
                rho_over_rho0=rho.tolist(), mdot_plane_over_mdot_start=mdot / gstar, min_M=float(M.min()),
                min_spacelike_margin_deg=float(margin.min()), coverage_fraction=1.0,
                level=dict(n_start=None, dtheta_kernel_deg=None, note="synthetic"))


def matched_inflow(plane, X, R, nr, half, p, gas):
    """Inlet p, T, U face values at the area-weighted face-centroid radius (C_y / cos h of the mesh inlet faces,
    linear interpolation of the file) and the discrete mass flux against the file integral of the same
    interpolant (two-point Gauss per file interval)."""
    rt = p["rt_m"]
    C, Sf = E13.end_faces(X, R, nr, half, "inlet")
    rc = C[:, 1] / math.cos(half)
    A = -Sf[:, 0]
    rf = np.asarray(plane["r_over_rt"], float) * rt
    g, W = gas["gamma"], gas["mol_weight"]
    Rg = E13.R_UNIVERSAL / W
    p0, T0 = p["p0_pa"], p["T0_k"]
    a0 = math.sqrt(g * Rg * T0)

    def q(name, rr):
        return np.interp(rr, rf, np.asarray(plane[name], float))
    rnd = np.vectorize(lambda v: float(E13.fmt(v)))
    pf, Tf = rnd(p0 * q("p_over_p0", rc)), rnd(T0 * q("T_over_T0", rc))
    uf, vf = rnd(a0 * q("u_over_a0", rc)), rnd(a0 * q("v_over_a0", rc))
    U = np.stack([uf, vf, np.zeros(nr)], axis=1)
    mdot_faces = float(np.sum(pf / (Rg * Tf) * uf * A))
    dr, rm = np.diff(rf), 0.5 * (rf[1:] + rf[:-1])
    mf = 0.0
    for s in (-1.0, 1.0):
        rq = rm + s * dr / (2.0 * math.sqrt(3.0))
        mf += float(np.sum(0.5 * dr * (p0 * q("p_over_p0", rq)) / (Rg * T0 * q("T_over_T0", rq)) * a0
                           * q("u_over_a0", rq) * rq))
    mdot_file = math.sin(2.0 * half) * mf
    rho_file = np.asarray(plane["rho_over_rho0"], float)
    rho_pt = np.asarray(plane["p_over_p0"], float) / np.asarray(plane["T_over_T0"], float)
    src = plane.get("source") or {}
    vals = dict(p=pf, T=Tf, U=U)
    return dict(
        mode="supersonic_plane", p0_pa=p0, T0_k=T0, bc_gamma=g,
        bc_gamma_policy="fixedValue p, T, U at the inlet (no gamma entry); outlet waveTransmissive uses the gas gamma",
        inflow_file=plane["path"], inflow_file_sha256=plane["sha256"], inflow_npz_sha256=plane.get("npz_sha256"),
        x_s_m=float(plane["x_s_over_rt"]) * rt, moc_source_fingerprint=E13.sha256_bytes(E13.canonical(E13.py(src))),
        plane_level=plane.get("level"), selected_for_cfd1a=plane.get("selected_for_cfd1a"),
        synthetic=bool(plane.get("synthetic")), cfd1a_eligible=bool(plane.get("selected_for_cfd1a")
                                                                    and not plane.get("synthetic")),
        face_radius_rule="area-weighted face-centroid radius C_y/cos(h) of the mesh inlet faces (OpenFOAM face "
                         "centre convention), linear interpolation of the file samples",
        n_inlet_faces=int(nr),
        mass_flux=dict(mdot_faces_kg_s=mdot_faces, mdot_file_kg_s=mdot_file, defect=mdot_faces / mdot_file - 1.0,
                       quadrature=("faces: sum p/(R T) u_x |S_f,x| of the written (15-digit) values; file: sin(2h) "
                                   "integral of rho u_x r dr of the linear interpolant, two-point Gauss per interval")),
        file_checks=dict(r_max_file_m=float(rf[-1]), r_inlet_m=float(R[0]),
                         r_max_vs_inlet_rel=float(rf[-1] / R[0] - 1.0),
                         rho_consistency_max_abs=float(np.max(np.abs(rho_file - rho_pt))),
                         min_M=plane.get("min_M"), min_spacelike_margin_deg=plane.get("min_spacelike_margin_deg"),
                         status=plane.get("status")),
        inlet_values_sha256=E13.sha256_bytes(np.ascontiguousarray(np.concatenate([pf, Tf, U.ravel()]),
                                                                  dtype="<f8").tobytes()),
        inlet_values=vals)


def find_plane_file(case, search_dir=B3_D6_DIR):
    """A moc_inflow_plane.v1 file for `case` with status PASS (and selected_for_cfd1a true) in the B3 directory."""
    hits = []
    for path in sorted(glob.glob(os.path.join(search_dir, f"moc_inflow_plane_{case}_*.json"))):
        try:
            hits.append(load_inflow_plane(path, case=case))
        except (ValueError, OSError, json.JSONDecodeError):
            continue
    return hits[0] if hits else None


D6_LEVELS = (("n128_dt0p03125", 128, 0.03125), ("n64_dt0p0625", 64, 0.0625))
CFD1A_RULE = "revision_spec.preregistered_policy.cfd1a_matching.plane_level"


def d6_result(d6_dir=B3_D6_DIR):
    path = os.path.join(d6_dir, "result.json")
    if not os.path.isfile(path):
        return None
    raw = open(path, "rb").read()
    return dict(json.loads(raw), _path=_rel(path), _sha256=_sha(raw))


def d6_status(res, case):
    if res is None:
        return "ABSENT"
    return (res.get("status_by_case") or {}).get(case, res.get("status"))


def _synthetic_nozzleB_plane(src, p, inputs):
    xs, rw, tw = choose_x_s(src, p)
    syn = synthetic_inflow_plane("nozzleB", xs / src["Rt"], rw / src["Rt"], tw, src["gamma"])
    path = os.path.join(inputs, "synthetic_inflow_plane_nozzleB.json")
    os.makedirs(inputs, exist_ok=True)
    with open(path, "w") as f:
        json.dump(syn, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    return load_inflow_plane(path, allow_synthetic=True, case="nozzleB")


def resolve_nozzleB_plane(choice, src, p, d6_dir=B3_D6_DIR, inputs=None):
    """nozzleB_matched inflow plane.  'auto': the B3 R2-D6 L* file when result.json reports Nozzle-B PASS, with L*
    = (128, 0.03125) if that level passes, else (64, 0.0625) (CFD1A_RULE); otherwise the synthetic plane and the
    real-data matched case UNAVAILABLE.  'synthetic' forces the synthetic plane; any other value is a file path."""
    res = d6_result(d6_dir)
    st = d6_status(res, "nozzleB")
    info = dict(d6_result=None if res is None else dict(path=res["_path"], sha256=res["_sha256"]), d6_status=st,
                rule=CFD1A_RULE)
    if choice not in ("auto", "synthetic"):
        plane = load_inflow_plane(choice, case="nozzleB")
        return plane, dict(info, status="AVAILABLE", selection="explicit path")
    if choice == "auto" and st == "PASS":
        per = ((res.get("hypotheses") or {}).get("D6") or {}).get("nozzleB") or {}
        want = next(((n, dt) for tag, n, dt in D6_LEVELS if per.get(tag) == "PASS"), None)
        ls = res.get("L_star") or {}
        if want is None or (ls.get("n_start"), ls.get("dtheta_kernel_deg")) != want:
            raise ValueError(f"R2-D6 L_star {ls} inconsistent with {CFD1A_RULE} (per-level {per})")
        tag = next(t for t, n, dt in D6_LEVELS if (n, dt) == want)
        path = os.path.join(d6_dir, f"moc_inflow_plane_nozzleB_{tag}.json")
        plane = load_inflow_plane(path, case="nozzleB")
        lv = plane.get("level") or {}
        if (lv.get("n_start"), lv.get("dtheta_kernel_deg")) != want:
            raise ValueError(f"{path}: level {lv} is not L* {want}")
        rec = {}
        for v in (res.get("plane_files_sha256") or {}).values():
            rec.update({os.path.basename(k): s for k, s in v.items()})
        name = os.path.basename(path)
        if name in rec and rec[name] != plane["sha256"]:
            raise ValueError(f"{path}: sha256 differs from the R2-D6 result record")
        npz = os.path.splitext(name)[0] + ".npz"
        if plane.get("npz_sha256") and npz in rec and rec[npz] != plane["npz_sha256"]:
            raise ValueError(f"{npz}: sha256 differs from the R2-D6 result record")
        return plane, dict(info, status="AVAILABLE", selection="auto: R2-D6 L* file", L_star=dict(
            n_start=want[0], dtheta_kernel_deg=want[1]), sha256_matches_d6_record=name in rec)
    if not inputs:
        raise ValueError("inputs (generated-inputs directory) is required; never the recorded opus_b_B1/inputs")
    plane = _synthetic_nozzleB_plane(src, p, inputs)
    reason = ("synthetic plane forced (--nozzleB-plane synthetic)" if choice == "synthetic" else
              f"R2-D6 Nozzle-B status {st}; the synthetic plane is used and the real-data matched case is UNAVAILABLE")
    return plane, dict(info, status="UNAVAILABLE", selection=choice, reason=reason)


# --------------------------------------------------------------------------- NASA-7
def fit_nasa7(T_nodes, cp_nodes, mol_weight, Tlow, Tcommon, Thigh, n_samples=400):
    """Constrained least-squares NASA-7 fit (cp and dcp/dT continuous at Tcommon) to a piecewise-linear cp(T)
    table; a5 gives ha(298.15 K) = 0 with h continuous, a6 gives s continuous."""
    Rg = E13.R_UNIVERSAL / mol_weight
    Tl = np.linspace(Tlow, Tcommon, n_samples)
    Th = np.linspace(Tcommon, Thigh, n_samples)
    yl = np.interp(Tl, T_nodes, cp_nodes) / Rg
    yh = np.interp(Th, T_nodes, cp_nodes) / Rg
    sc = 1000.0
    Al = np.vander(Tl / sc, 5, increasing=True)
    Ah = np.vander(Th / sc, 5, increasing=True)
    A = np.zeros((2 * n_samples, 10))
    A[:n_samples, :5], A[n_samples:, 5:] = Al, Ah
    y = np.concatenate([yl, yh])
    tc = Tcommon / sc
    c0 = np.array([tc ** i for i in range(5)])
    c1 = np.array([i * tc ** (i - 1) if i else 0.0 for i in range(5)])
    Cm = np.vstack([np.concatenate([c0, -c0]), np.concatenate([c1, -c1])])
    K = np.block([[2.0 * A.T @ A, Cm.T], [Cm, np.zeros((2, 2))]])
    b = np.linalg.solve(K, np.concatenate([2.0 * A.T @ y, np.zeros(2)]))[:10]
    lo5 = b[:5] / sc ** np.arange(5)
    hi5 = b[5:] / sc ** np.arange(5)

    def H(a, T):
        return ((((a[4] / 5.0 * T + a[3] / 4.0) * T + a[2] / 3.0) * T + a[1] / 2.0) * T + a[0]) * T

    def S(a, T):
        return a[0] * math.log(T) + (((a[4] / 4.0 * T + a[3] / 3.0) * T + a[2] / 2.0) * T + a[1]) * T
    a5l = -H(lo5, 298.15)
    a6l = -S(lo5, 298.15)
    a5h = H(lo5, Tcommon) + a5l - H(hi5, Tcommon)
    a6h = S(lo5, Tcommon) + a6l - S(hi5, Tcommon)
    low = [float(v) for v in lo5] + [float(a5l), float(a6l)]
    high = [float(v) for v in hi5] + [float(a5h), float(a6h)]
    n7 = E13.Nasa7(dict(Tlow=Tlow, Tcommon=Tcommon, Thigh=Thigh, low=low, high=high))
    Td = np.linspace(Tlow, Thigh, 2001)
    cpt = np.interp(Td, T_nodes, cp_nodes)
    cpf = n7.cp_R(Td) * Rg
    rel = np.abs(cpf / cpt - 1.0)
    lo_n7 = E13.Nasa7(dict(Tlow=Tlow, Tcommon=Thigh, Thigh=Thigh, low=low, high=low))
    tc = np.array([Tcommon])
    jump = dict(cp_R=float(n7.cp_R(tc)[0] - lo_n7.cp_R(tc)[0]), h_R=float(n7.h_R(tc)[0] - lo_n7.h_R(tc)[0]),
                s_R=float(n7.s_R(tc)[0] - lo_n7.s_R(tc)[0]))
    return low, high, dict(max_rel_cp_residual=float(rel.max()), rms_rel_cp_residual=float(np.sqrt(np.mean(rel ** 2))),
                           n_check=int(Td.size), jumps_at_Tcommon=jump,
                           method="KKT least squares in T/1000 (quartic cp/R per range), 400 samples per range")


def manufactured_nasa7_set():
    m = MANUFACTURED_CP
    low, high, rep = fit_nasa7(m["T_nodes_k"], m["cp_J_per_kgK"], m["mol_weight_kg_per_kmol"], 200.0, 1000.0, 3800.0)
    return dict(schema=NASA7_SCHEMA, label="manufactured_probe_e03_table", basis="manufactured_probe",
                molWeight_kg_per_kmol=m["mol_weight_kg_per_kmol"], Tlow=200.0, Tcommon=1000.0, Thigh=3800.0,
                low=low, high=high, source=dict(table=m["source"], T_nodes_k=list(m["T_nodes_k"]),
                                                cp_J_per_kgK=list(m["cp_J_per_kgK"])),
                fit_report=rep, note="CFD0 runtime probe of the janaf dictionary only; never a CFD1c or T1b set")


def write_nasa7(path, d):
    data = (json.dumps(d, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return _sha(data)


def load_nasa7(path):
    raw = open(path, "rb").read()
    d = json.loads(raw)
    miss = [k for k in NASA7_INPUT_SLOT["required_keys"] if k not in d]
    if miss or d.get("schema") != NASA7_SCHEMA:
        raise ValueError(f"NASA-7 input {path}: schema or keys {miss}")
    if d["basis"] not in NASA7_INPUT_SLOT["basis_values"]:
        raise ValueError(f"NASA-7 input {path}: basis {d['basis']!r}")
    vals = [d["Tlow"], d["Tcommon"], d["Thigh"], d["molWeight_kg_per_kmol"]] + list(d["low"]) + list(d["high"])
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
        raise ValueError(f"NASA-7 input {path}: non-finite or non-numeric values")
    E13.Nasa7(d)
    return dict(d, path=_rel(path), sha256=_sha(raw))


def janaf_gas(n7set):
    return dict(model="nasa7_frozen", mol_weight=float(n7set["molWeight_kg_per_kmol"]),
                nasa7=dict(Tlow=n7set["Tlow"], Tcommon=n7set["Tcommon"], Thigh=n7set["Thigh"], low=list(n7set["low"]),
                           high=list(n7set["high"]), label=n7set["label"], basis=n7set["basis"],
                           input_path=n7set.get("path"), sha256=n7set.get("sha256"),
                           fit_report=n7set.get("fit_report")))


# --------------------------------------------------------------------------- plans
def _case_id(family, variant, suffix):
    return "_".join(s for s in (family, variant, suffix) if s)


def family_plans(ctx, families=FAMILIES):
    """Case plans and UNAVAILABLE records.  ctx: nozzleB_src, p (E13 parameters), base, nozzleB_plane,
    top_plane, nasa7, include_l4_matched, kl_sensitivities, ds, inputs (dir for contour CSVs)."""
    base, p0 = ctx.get("base", BASE_LEVEL), ctx["p"]
    gc = geometry_consistent_levels(base)
    plans, unavailable = [], []
    src = ctx["nozzleB_src"]
    nb_p = dict(p0, gamma=src["gamma"])
    nb_sl = dict(kl_variants_to_compare=["KL-V0", "KL-V3"], Ru_over_rt=src["Ru"], Rd_over_rt=src["Rd"],
                 moc_starting_line_method=src["config"].get("starting_line_method"))
    nb_cs = dict(kind="t19_" + str(src["kind"]), path=sorted(src["files"]), sha256=src["files"])

    def nb_full(p):
        return E13.build_wall(src, p)
    if "nozzleB_fullconv" in families:
        for lv in gc:
            plans.append(dict(family="nozzleB_fullconv", variant="", lv=lv, p=nb_p, src=src, wall_key=("nozzleB_full",),
                              wall_fn=nb_full, spec=dict(start_line_identity=nb_sl, contour_source=nb_cs)))
    if "nozzleB_matched" in families:
        plane = ctx.get("nozzleB_plane")
        if plane is None:
            unavailable.append(dict(family="nozzleB_matched", status="UNAVAILABLE",
                                    reason="no moc_inflow_plane.v1 file with status PASS and selected_for_cfd1a"))
        else:
            xs = float(plane["x_s_over_rt"]) * src["Rt"]

            def nb_match(p, xs=xs):
                return E13.build_wall(src, p, x_start=xs)
            sl = dict(nb_sl, plane_start_line_variant=(plane.get("source") or {}).get("start_line_variant"),
                      note="CFD1a cannot detect start-line or kernel error (shared by plane and compared value)")
            lvs = geometry_consistent_levels(base, include_l4=ctx.get("include_l4_matched", True)) + \
                fixed_polyline_levels(base) + [wedge_level(base)]
            for lv in lvs:
                plans.append(dict(family="nozzleB_matched", variant="", lv=lv, p=nb_p, src=src,
                                  wall_key=("nozzleB_matched", xs), wall_fn=nb_match, plane=plane,
                                  spec=dict(start_line_identity=sl, contour_source=nb_cs)))
    inputs = ctx.get("inputs")
    if not inputs:
        raise ValueError("ctx['inputs'] is required (generated-inputs directory; never the recorded opus_b_B1/inputs)")
    ds = ctx.get("ds", 2.0e-5)
    if "top_fullconv" in families or "top_matched" in families:
        x, r, labels, th, meta = top_contour_arrays()
        path = os.path.join(inputs, "top_e10_bezier_contour.csv")
        write_contour_csv(path, x, r, labels, th)
        top = contour_from_csv(path)
        top_src = dict(Rt=1.0, kind="top_e10_bezier", files={top["source"]["path"]: top["source"]["sha256"]},
                       Ru=meta["Ru_m"] / TOP_E10["Rt"], Rd=meta["Rd_m"] / TOP_E10["Rt"], config={}, gamma=TOP_E10["gamma"])
        top_p = dict(p0, gamma=TOP_E10["gamma"])
        top_cs = dict(top["source"], contour_sha256=top["sha256"], generator=meta, normalisation="x/R_t, r/R_t (R_t "
                      "0.02 m in the call); mesh scale rt_m")
        top_sl = dict(kl_variants_to_compare=["KL-V0", "KL-V3"], Ru_over_rt=top_src["Ru"], Rd_over_rt=top_src["Rd"],
                      moc_starting_line_method="kliegel_levine (E10 host bounded net)")
        if "top_fullconv" in families:
            for lv in gc:
                plans.append(dict(family="top_fullconv", variant="", lv=lv, p=top_p, src=top_src, wall_key=("top",),
                                  wall_fn=lambda p, c=top: build_wall_generic(c, p, ds),
                                  spec=dict(start_line_identity=top_sl, contour_source=top_cs, source_contour=top_cs)))
        if "top_matched" in families:
            tplane = ctx.get("top_plane")
            if tplane is None:
                unavailable.append(dict(family="top_matched", status="UNAVAILABLE",
                                        reason=("no TOP moc_inflow_plane.v1 file with status PASS found under "
                                                f"{_rel(ctx.get('top_plane_search_dir', B3_D6_DIR))}"),
                                        rule="top_matched only when a TOP inflow file with status PASS exists",
                                        **({"d6_top_status": ctx["top_d6_status"]} if ctx.get("top_d6_status")
                                           else {})))
            else:
                ctop = clip_contour(top, float(tplane["x_s_over_rt"]))
                for lv in gc:
                    plans.append(dict(family="top_matched", variant="", lv=lv, p=top_p, src=top_src,
                                      wall_key=("top_matched", float(tplane["x_s_over_rt"])), plane=tplane,
                                      wall_fn=lambda p, c=ctop: build_wall_generic(c, p, ds),
                                      spec=dict(start_line_identity=top_sl, contour_source=top_cs, source_contour=top_cs)))
    if "rao_fullconv" in families:
        x, r, labels, th, meta = rao_contour_arrays()
        path = os.path.join(inputs, "rao_e10_bvp_contour.csv")
        write_contour_csv(path, x, r, labels, th)
        rao = contour_from_csv(path)
        rao_src = dict(Rt=1.0, kind="rao_e10_bvp", files={rao["source"]["path"]: rao["source"]["sha256"]},
                       Ru=meta["Ru_m"] / TOP_E10["Rt"], Rd=meta["Rd_m"] / TOP_E10["Rt"], config={},
                       gamma=RAO_E10["gamma"])
        rao_p = dict(p0, gamma=RAO_E10["gamma"])
        rao_cs = dict(rao["source"], contour_sha256=rao["sha256"], generator=meta, normalisation="x/R_t, r/R_t (R_t "
                      "0.02 m in the CSV); mesh scale rt_m")
        rao_sl = dict(kl_variants_to_compare=["KL-V0", "KL-V3"], Ru_over_rt=rao_src["Ru"], Rd_over_rt=rao_src["Rd"],
                      moc_starting_line_method="kliegel_levine (solve_rao_bvp kernel)")
        for lv in gc:
            plans.append(dict(family="rao_fullconv", variant="", lv=lv, p=rao_p, src=rao_src, wall_key=("rao",),
                              wall_fn=lambda p, c=rao: build_wall_generic(c, p, ds),
                              spec=dict(start_line_identity=rao_sl, contour_source=rao_cs, source_contour=rao_cs)))
    if "rao_eng13_fullconv" in families:
        x, r, labels, th, meta = rao_eng13_contour_arrays()
        path = os.path.join(inputs, "rao_eng13_bvp_contour.csv")
        write_contour_csv(path, x, r, labels, th)
        eng = contour_from_csv(path)
        eng_src = dict(Rt=1.0, kind="rao_eng13_bvp_jax", files={eng["source"]["path"]: eng["source"]["sha256"]},
                       Ru=RAO_ENG13["throat_upstream_radius_factor"], Rd=RAO_ENG13["throat_downstream_radius_factor"],
                       config={}, gamma=RAO_ENG13["gamma"])
        eng_p = dict(p0, gamma=RAO_ENG13["gamma"])
        eng_cs = dict(eng["source"], contour_sha256=eng["sha256"], generator=meta, normalisation="x/R_t, r/R_t (R_t "
                      "0.02 m in the CSV); mesh scale rt_m")
        eng_sl = dict(kl_variants_to_compare=["KL-V0", "KL-V3"], Ru_over_rt=eng_src["Ru"], Rd_over_rt=eng_src["Rd"],
                      moc_starting_line_method="kliegel_levine (solve_rao_bvp kernel, JAX backend)")
        for lv in gc:
            plans.append(dict(family="rao_eng13_fullconv", variant="", lv=lv, p=eng_p, src=eng_src,
                              wall_key=("rao_eng13",), wall_fn=lambda p, c=eng: build_wall_generic(c, p, ds),
                              spec=dict(start_line_identity=eng_sl, contour_source=eng_cs, source_contour=eng_cs)))
    if "janaf_fullconv" in families:
        n7 = ctx.get("nasa7")
        if n7 is None:
            unavailable.append(dict(family="janaf_fullconv", status="UNAVAILABLE",
                                    reason="lrekit cannot build a frozen cp(T) table for a declared mixture offline",
                                    evidence=LREKIT_FROZEN_TABLE_EVIDENCE, input_slot=NASA7_INPUT_SLOT,
                                    consequence=("CFD1c has no reference set; T1b stays UNDETERMINED and the H4 "
                                                 "variable-gas part stays open (revision_spec writer_checks)")))
        else:
            variant = "manufactured" if n7.get("basis") == "manufactured_probe" else ""
            for lv in (gc[:1] if variant else gc):
                plans.append(dict(family="janaf_fullconv", variant=variant, lv=lv, p=nb_p, src=src,
                                  wall_key=("nozzleB_full",), wall_fn=nb_full, gas=janaf_gas(n7),
                                  spec=dict(start_line_identity=nb_sl, contour_source=nb_cs,
                                            cfd1c_eligible=n7.get("basis") != "manufactured_probe")))
    if "kl_throat" in families:
        for name, R, g in KL_VARIANTS:
            sens = [("", {})] + (list(KL_SENSITIVITIES) if (ctx.get("kl_sensitivities", True) and name == "R1p5_g1p23")
                                 else [])
            for sname, over in sens:
                geom = dict(KL_GEOMETRY, **over)
                x, r, labels, th = kl_contour_arrays(R, geom["convergent_half_angle_deg"], geom["contraction_ratio"],
                                                     geom["divergent_half_angle_deg"], geom["exit_area_ratio"])
                tag = name + (f"_{sname}" if sname else "")
                path = os.path.join(inputs, f"kl_throat_{tag}_contour.csv")
                write_contour_csv(path, x, r, labels, th)
                con = contour_from_csv(path)
                ksrc = dict(Rt=1.0, kind=f"kl_throat_{tag}", files={con["source"]["path"]: con["source"]["sha256"]},
                            Ru=R, Rd=R, config={}, gamma=g)
                kcs = dict(con["source"], contour_sha256=con["sha256"], geometry=geom, R_over_rt=R)
                ksl = dict(kl_variants_to_compare=["KL-V0", "KL-V3"], Ru_over_rt=R, Rd_over_rt=R,
                           note="symmetric throat; Cuffel R = 0.625 data via B0 for the gamma 1.4 case")
                lvs = gc if not sname else [dict(gc[1], case_suffix=f"{sname}_L2",
                                                 role=f"KL model-assessment sensitivity {sname} at L2 (report-only)")]
                for lv in lvs:
                    plans.append(dict(family="kl_throat", variant=name, lv=lv, p=dict(p0, gamma=g), src=ksrc,
                                      wall_key=("kl", tag), wall_fn=lambda p, c=con: build_wall_generic(c, p, ds),
                                      spec=dict(start_line_identity=ksl, contour_source=kcs, source_contour=kcs)))
    for pl in plans:
        pl["case_id"] = _case_id(pl["family"], pl["variant"], pl["lv"]["case_suffix"])
        if pl["family"] in FAMILY_MAX_CO:  # applied here so the case set and the dry-run set agree (review MINOR-3)
            pl["max_co"] = FAMILY_MAX_CO[pl["family"]]
    return plans, unavailable


def build_case(plan, walls, run_mode="production", extra_spec=None):
    lv = plan["lv"]
    p = dict(plan["p"], turn_limit_deg=lv["turn_limit_deg"], coarse_dx_rt=lv["coarse_dx_rt"],
             wedge_total_deg=lv["wedge_total_deg"])
    if plan.get("max_co") is not None:
        p["max_co"] = float(plan["max_co"])
    key = tuple(plan["wall_key"]) + (lv["turn_limit_deg"], lv["coarse_dx_rt"])
    if key not in walls:
        walls[key] = plan["wall_fn"](p)
    X, R, sec, geo = walls[key]
    factor = int(lv["axial_cells_per_block"])
    p["coarse_nr"] = int(lv["nr"]) // factor
    half = 0.5 * math.radians(p["wedge_total_deg"])
    spec = dict(plan["spec"], family=plan["family"], case_id=plan["case_id"], level=lv["level"], run_mode=run_mode,
                role=lv["role"], n_subdomains=4 * int(lv["factor"]),
                refinement=dict(factor=lv["factor"], turn_limit_deg=lv["turn_limit_deg"], coarse_dx_rt=lv["coarse_dx_rt"],
                                nr=lv["nr"], geometry_consistent=lv["geometry_consistent"],
                                axial_cells_per_block=factor))
    gas = plan.get("gas")
    if gas is not None:
        g_m = E13.gas_model(p, gas)
        ft = E13.flow_through(X, R, plan["src"]["Rt"] * p["rt_m"], E13.Q1D(g_m, p["p0_pa"], p["T0_k"]))
        n7 = dict(gas["nasa7"], cfd1c_eligible=bool(plan["spec"].get("cfd1c_eligible", True)))
        n7["coverage"] = dict(T_min_q1d_k=ft["T_min_q1d_k"], T0_k=p["T0_k"],
                              covers_flow=bool(n7["Tlow"] <= 0.8 * ft["T_min_q1d_k"] and n7["Thigh"] >= p["T0_k"]),
                              policy="Tlow <= 0.8 T_min(Q1D) and Thigh >= T0 (project policy); runtime clamping is "
                                     "detected from the janaf warning 'out of temperature range' (janafThermoI.H:117-120)")
        spec["gas"] = dict(gas, nasa7=n7)
    else:
        g_m = E13.gas_model(p, None)
    if plan.get("plane") is not None:
        spec["inflow"] = matched_inflow(plan["plane"], X, R, int(lv["nr"]), half, p, g_m)
    spec.update(extra_spec or {})
    return E13.build_package(plan["src"], p, lv["level"], factor, X, R, sec, geo, np.ones(len(X) - 1, dtype=int), spec)


def write_built(out_dir, plan, built):
    files, man, mesh = built
    dest = os.path.join(out_dir, plan["family"], plan["case_id"])
    E13.write_case(files, dest, {E13.WALL_FACES_NAME: mesh["wall_faces_npz"]})
    return dest


def choose_x_s(src, p, grid=0.01, m_min=1.10, margin_min_deg=5.0):
    """Synthetic-plane station: smallest x on a 0.01 R_t grid in [x_B, x_E/2] with 1-D M >= 1.10 and wall margin
    90 deg - theta_w - mu >= 5 deg (mirrors the R2-D6 rule with 1-D states)."""
    from scipy.interpolate import PchipInterpolator
    w = src["wall_raw"]
    xu, iu = np.unique(w[:, 0], return_index=True)
    pch = PchipInterpolator(xu, w[iu, 1], extrapolate=False)
    xB = src["Rd"] * src["Rt"] * math.sin(src["theta_B"])
    x = math.ceil(xB / grid - 1e-9) * grid
    while x <= 0.5 * src["E"][0]:
        rw = float(pch(x))
        M = E13.mach_from_area_ratio((rw / src["Rt"]) ** 2, src["gamma"])
        tw = math.atan(float(pch(x, 1)))
        if M >= m_min and 90.0 - math.degrees(abs(tw)) - math.degrees(math.asin(1.0 / M)) >= margin_min_deg:
            return round(x, 10), rw, tw
        x += grid
    raise RuntimeError("no admissible synthetic plane station")


# --------------------------------------------------------------------------- main
FAMILY_MAX_CO = {}  # per-family maxCo override (e.g. {"top_fullconv": 0.15} only if its V6 short start fails)
DECISIONS_PENDING_OWNER = [
    dict(id="D-stat-1", text=("binding stationarity measurands (CF_wall per step, block/window-mean mass + Celik "
                              "relative + swirl gate) proposed AFTER CFD data (job25, L1fix*, L1cf, L2map); every case "
                              "is reported under both gate sets; the original gates remain FAIL for this solver "
                              "because of exit-band flicker (MEASURED L1fix3 cf_drift 3.3e-4)"),
         status="PENDING owner; post-data; dual reporting via moc_ext_cfd_uncertainty.stationarity_report_v2"),
    dict(id="D-stat-2", text="the window-mean CF_wall is the GCI C_F",
         status="PENDING owner; post-data; dual reporting"),
    dict(id="D-grading-B", text=("the writer station rule coarsens dx ~13x over 13 cells right after arc end B; the "
                                 "wall recompression sits at fixed cell offsets from it (MEASURED V2_tmp/dxB.py, "
                                 "cellidx.py); decide after the L1 grading diagnostic (F7) before L3 production"),
         status="PENDING owner; diagnostic not run"),
    dict(id="D-swirl-ratio", text=("one definition of the swirl block ratio: FINAL_PLAN F5 puts the 1.25 limit on block "
                                   "means of volAverage(magSqr(U_z)) (implemented default), its V2/V3 text on the vol-rms "
                                   "(1.25 rms = 1.5625 mean-square). MEASURED C_V3_L1 last T_ft: 1.53 mean-square (FAIL) "
                                   "vs 1.24 rms (PASS by 0.8 %); both ratios and the ln-growth per T_ft are reported"),
         status="PENDING owner; settle before any production data"),
    dict(id="D-inlet-pitch", text=("directionMixed leaves the inlet U_x/U_r zeroGradient (first-cell extrapolation); "
                                   "trigger (verify_protocol F1): revisit the inlet if the settled inletU areaAverage "
                                   "angle minus inlet_flow_angle_reference_deg differs between levels by > 0.1 deg; see "
                                   "the fix-up report for the measured L1/L2 values"),
         status="PENDING owner; evaluate on the settled L1/L2 values"),
    dict(id="D-production-gate", text=("only nozzleB_fullconv L1/L2 have run past 10 steps with template v2; "
                                       "top_fullconv (F3 mandatory, dr/dx 84-89), kl_throat, matched, janaf and every "
                                       "L3 have only the 10-step dry run. Do not launch 10-T_ft production for them "
                                       "until the V6 short starts and the L2 >= 1 T_ft continuation pass; L3 also "
                                       "needs one chained Slurm restart on the cluster. MEASURED L2 continuation "
                                       "(XPS, to 2.5 T_ft): the literal V2 swirl cap vol-rms <= 0.1 m/s FAILS "
                                       "(0.31-0.33 m/s from 1.1 T_ft, flat; the cap was set on the < 0.5 T_ft "
                                       "start-up; L1 saturates at 0.27-0.29 m/s under the V3 cap of 0.5 m/s); "
                                       "the owner restates or accepts the L2 swirl cap before production"),
         status="PENDING owner; OPEN until V6 and the L2 continuation pass")]


REV2 = os.path.join(E13.PLAN, "rev2")
# Recorded original sets: nothing at or below these paths is ever cleared or written (fix-up of review MAJOR-2).
PROTECTED_SUBTREES = tuple(os.path.join(PKG, d) for d in ("cases", "cfd0_dry_run", "inputs", "e13", "of13_refs",
                                                           "of13_refs_stage2"))
GENERATED_MARKER = ".moc_ext_generated"  # written first into every output directory this tool creates
TOOL_MANIFESTS = ("case_set_manifest.json", "cfd0_dry_run_manifest.json", GENERATED_MARKER)


def _real(path):
    return os.path.realpath(os.path.abspath(path))


def _inside(path, root):
    """True when the resolved path equals root or lies below it."""
    path, root = _real(path), _real(root)
    return os.path.commonpath([path, root]) == root


def guard_out(out, default, overwrite_default=False):
    """--out must lie strictly below rev2/, must not be a package root, and must not be at or below a recorded
    original set (cases, cfd0_dry_run, inputs, e13, of13_refs*).  --overwrite-default permits only out == default
    itself (deliberate in-place regeneration of the recorded set), never a sub-directory of it.  Paths are resolved
    with realpath, so symlinks and '..' cannot bypass the check."""
    o, rev2 = _real(out), _real(REV2)
    if not _inside(o, rev2):
        raise SystemExit("output must be under builds/moc_extensions_plan_2026-11-21/rev2/")
    if o in (rev2, _real(PKG), _real(E13.PLAN)):
        raise SystemExit("refusing to rmtree a package root")
    exact_ok = overwrite_default and o == _real(default)
    for prot in PROTECTED_SUBTREES + (default,):
        if _inside(o, prot) and not exact_ok:
            raise SystemExit(f"refusing to write at or below the recorded original set {prot} "
                             "(only out == default itself, with --overwrite-default)")


def clear_out(out):
    """Remove an existing output directory only if this tool created it (it holds the generated-set marker or one of
    this tool's manifests) or it is empty; then recreate it with the marker.  Anything else is refused, so a
    mistyped --out can never delete research or recorded data."""
    if os.path.lexists(out):
        if os.path.islink(out) or not os.path.isdir(out):
            raise SystemExit(f"refusing to replace {out}: not a plain directory")
        entries = os.listdir(out)
        if entries and not any(m in entries for m in TOOL_MANIFESTS):
            raise SystemExit(f"refusing to rmtree {out}: non-empty and not created by this tool (no "
                             f"{' / '.join(TOOL_MANIFESTS)}); remove it by hand or choose a new --out")
        shutil.rmtree(out)
    os.makedirs(out)
    with open(os.path.join(out, GENERATED_MARKER), "w") as f:
        f.write("generated by tests/experiments/nozzle (moc_ext CFD case tools); safe to regenerate\n")


def resolve_inputs_dir(out, inputs=None, overwrite_default=False):
    """Generated inputs (contour CSVs, synthetic plane, NASA-7 probe) go next to the output set, never into the
    recorded rev2/opus_b_B1/inputs (generated on the Mac; regenerating on another machine changes the last bits of
    the contour and NASA-7 floats) unless --overwrite-default, and never into any other recorded original set.
    Resolved with realpath.  --overwrite-default unlocks the recorded inputs only when out is itself one of the
    recorded default sets (opus_b_B1/cases or cfd0_dry_run), i.e. a deliberate in-place regeneration; with any other
    out the recorded inputs stay protected."""
    d = _real(inputs) if inputs else os.path.join(os.path.dirname(_real(out)), "inputs")
    in_place = _real(out) in (_real(os.path.join(PKG, "cases")), _real(os.path.join(PKG, "cfd0_dry_run")))
    if overwrite_default and in_place and d == _real(INPUTS):
        return d
    for prot in PROTECTED_SUBTREES:
        if _inside(d, prot):
            raise SystemExit(f"refusing to write generated inputs at or below the recorded {prot} "
                             "(the recorded inputs directory itself only with --overwrite-default)")
    return d


def _alarm(sig, frame):
    raise TimeoutError("hard in-process time limit reached")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--nozzleB-plane", default="auto",
                    help="auto (R2-D6 L* file if D6 Nozzle-B PASS, else synthetic), synthetic, or a file path")
    ap.add_argument("--nasa7-json", default=None, help="NASA-7 frozen set (input slot; default: none -> UNAVAILABLE)")
    ap.add_argument("--time-limit-s", type=int, default=1700)
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help=f"comma-separated subset of {FAMILIES + OPTIONAL_FAMILIES} (default: the recorded B1 set)")
    ap.add_argument("--overwrite-default", action="store_true")
    ap.add_argument("--inputs", default=None,
                    help="directory for the generated contour CSVs and synthetic plane (default: <out>/../inputs; the "
                         "recorded rev2/opus_b_B1/inputs only with --overwrite-default)")
    args = ap.parse_args(argv)
    families = tuple(f for f in args.families.split(",") if f)
    unknown = set(families) - set(FAMILIES + OPTIONAL_FAMILIES)
    if unknown:
        ap.error(f"unknown families: {sorted(unknown)}")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(args.time_limit_s)
    t0 = time.time()
    out = os.path.abspath(args.out)
    guard_out(out, OUT_DEFAULT, args.overwrite_default)
    inputs = resolve_inputs_dir(out, args.inputs, args.overwrite_default)
    clear_out(out)
    src = E13.load_source("refined")
    p = dict(E13.DEFAULTS, gamma=src["gamma"])
    inputs_sha = {}
    plane, plane_info = resolve_nozzleB_plane(args.nozzleB_plane, src, p, inputs=inputs)
    inputs_sha[plane["path"]] = plane["sha256"]
    if plane.get("npz_sha256"):
        inputs_sha[os.path.splitext(plane["path"])[0] + ".npz"] = plane["npz_sha256"]
    nasa7 = load_nasa7(args.nasa7_json) if args.nasa7_json else None
    top_plane = find_plane_file("top")
    ctx = dict(nozzleB_src=src, p=p, base=BASE_LEVEL, nozzleB_plane=plane, top_plane=top_plane, nasa7=nasa7,
               inputs=inputs,
               include_l4_matched=True, kl_sensitivities=True, top_plane_search_dir=B3_D6_DIR,
               top_d6_status=d6_status(d6_result(), "top"))
    plans, unavailable = family_plans(ctx, families)
    walls, manifests, cases = {}, [], {}
    for pl in plans:
        t1 = time.time()
        built = build_case(pl, walls)
        files2, _, mesh2 = build_case(pl, walls)
        det = built[0] == files2 and built[2]["wall_faces_npz"] == mesh2["wall_faces_npz"]
        dest = write_built(out, pl, built)
        man = built[1]
        manifests.append(man)
        cases[pl["case_id"]] = dict(
            family=pl["family"], level=man["level"], dir=_rel(dest), fingerprint=man["case_fingerprint_sha256"],
            n_cells=man["mesh_and_numerics"]["n_cells"], n_blocks=man["mesh_and_numerics"]["n_blocks"],
            static_checks_all_pass=man["static_checks"]["all_pass"],
            wall_face_closure_passed=man["gates"]["wall_face_closure_passed"], deterministic=bool(det),
            closed_surface_rel=man["geometry"]["closed_surface_check"]["closed_surface_rel"],
            wall_sum_Sf_x_rel_err=man["geometry"]["closed_surface_check"]["wall_sum_Sf_x_rel_err"],
            flow_through_integral_s=man["run_controls"]["flow_through_integral_s"],
            flow_through_ratio=man["run_controls"]["flow_through_ratio_integral_over_L_Ue"],
            max_chord_turn_deg=man["geometry"]["max_chord_turn_deg"],
            polyline_turn_ok=man["geometry"]["faceting"]["polyline_turn_ok"],
            inflow_defect=(man["inflow"].get("mass_flux") or {}).get("defect"),
            wedge_total_deg=man["geometry"]["wedge_total_deg"], build_s=round(time.time() - t1, 2))
        print(pl["case_id"], cases[pl["case_id"]]["n_cells"], cases[pl["case_id"]]["static_checks_all_pass"],
              cases[pl["case_id"]]["deterministic"], round(time.time() - t0, 1), flush=True)
    plan_doc = E13.comparison_plan(src, manifests)
    with open(os.path.join(out, "comparison_plan.json"), "w") as f:
        json.dump(plan_doc, f, indent=1)
    ok = all(c["static_checks_all_pass"] and c["wall_face_closure_passed"] and c["deterministic"]
             and c["polyline_turn_ok"] for c in cases.values())
    set_manifest = dict(
        schema="raosim.moc_ext.cfd_case_families.case_set.v1", template_version=E13.TEMPLATE_VERSION,
        status="PASS" if ok else "FAIL", runtime_compatibility=E13.RUNTIME_STATUS, solver_executed=False,
        families=list(families), cases=cases, unavailable=unavailable, inputs_sha256=inputs_sha,
        nozzleB_plane=dict(path=plane["path"], sha256=plane["sha256"], npz_sha256=plane.get("npz_sha256"),
                           synthetic=bool(plane.get("synthetic")), level=plane.get("level"),
                           selected_for_cfd1a=plane.get("selected_for_cfd1a"), x_s_over_rt=plane.get("x_s_over_rt"),
                           note=("synthetic plane in use (real-data matched case UNAVAILABLE)" if plane.get("synthetic")
                                 else "B3 R2-D6 L* file (interfaces.moc_inflow_plane_v1)")),
        nozzleB_matched_real_data=plane_info,
        levels=dict(geometry_consistent=geometry_consistent_levels(BASE_LEVEL, True),
                    fixed_polyline=fixed_polyline_levels(BASE_LEVEL), wedge=wedge_level(BASE_LEVEL)),
        stationarity=E13.STATIONARITY, git_head=E13.git_head_noproc(),
        decisions_pending_owner=DECISIONS_PENDING_OWNER, family_max_co=dict(FAMILY_MAX_CO),
        numerics=E13.numerics_decisions(E13.DEFAULTS["max_co"]),
        script_sha256={_rel(__file__): E13.sha256_file(__file__), _rel(E13.__file__): E13.sha256_file(E13.__file__)},
        set_fingerprint_sha256=E13.sha256_bytes(E13.canonical({k: v["fingerprint"] for k, v in cases.items()})),
        wall_time_s=time.time() - t0, processes_spawned=0)
    with open(os.path.join(out, "case_set_manifest.json"), "w") as f:
        json.dump(E13.py(set_manifest), f, indent=1)
    signal.alarm(0)
    print(json.dumps(dict(status=set_manifest["status"], n_cases=len(cases), unavailable=[u["family"] for u in unavailable],
                          wall_time_s=round(time.time() - t0, 1))))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
