"""R2-D7 (numerical verification, opt-in diagnostic): forward restart of the E07b harness from the D6 inflow plane.

Opt-in rev2 diagnostic (work package B3, stage 2). Initial-line nodes on x = x_s are built from the L* moc_inflow_plane.v1
file (linear interpolant of its samples, plane data held fixed; n_plane uniform r in [0, r_top]), checked spacelike, and
marched with march_limited on the same 48/64 Nozzle-B wall to x_E. (a) Self-consistency at (129, 0.03125 deg) against
the level-L* net's own exit functionals; (b) only if (a) passes, a restart ladder under the D5 time guard with GCI via
B2's moc_ext_cfd_uncertainty. No harness change is made; a march that cannot reach x_E makes D7 UNAVAILABLE. Inputs
are refused (UNAVAILABLE, nothing marched) unless the plane, the D6 net and the D5 reference are one MOC data set.
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d7_plane_restart
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

from tests.experiments.nozzle import moc_ext_e00_common as C
from tests.experiments.nozzle.moc_ext_r2_d1_tdk_factor import r2_dir, write_result
from tests.experiments.nozzle.moc_ext_r2_d5_fixed_wall_ladder import (MAX_RRCS, PROJECTION_LIMIT_S, TOTAL_LIMIT_S,
                                                                      child_timeout, corrector_tolerances,
                                                                      iteration_tolerance, ladder_gci, project_l4)

LADDER = (("R1", 33, 0.125), ("R2", 65, 0.0625), ("R3", 129, 0.03125), ("R4", 257, 0.015625))
GATE_LABEL = "R3"
GATE_TOL = {"cf_rel": 1e-4, "mdot_rel": 1e-4, "mbar_abs": 5e-4}
WALL_X = (1.0, 1.5, 2.0, 2.5)
EXIT_R_FRAC = (0.0, 0.5, 0.9)
PLANE_SCHEMA = "raosim.moc_ext.moc_inflow_plane.v1"
D5_RESULT = C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B3/r2_d5/result.json"
D6_DIR = C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B3/r2_d6"
E07B_SCRIPT = C.REPO / "tests/experiments/nozzle/moc_ext_e07b_exit_limited_replay.py"
UNC_SCRIPT = C.REPO / "tests/experiments/nozzle/moc_ext_cfd_uncertainty.py"


def plane_path(n_start, dth):
    from tests.experiments.nozzle.moc_ext_r2_d6_inflow_plane import level_tag
    return D6_DIR / f"moc_inflow_plane_nozzleB_{level_tag(n_start, dth)}.json"


def load_plane(path):
    doc = json.load(open(path))
    if doc.get("schema") != PLANE_SCHEMA:
        raise ValueError(f"not a {PLANE_SCHEMA} file: {path}")
    if doc.get("status") != "PASS" or not doc.get("selected_for_cfd1a"):
        raise ValueError(f"plane {path} is not the PASS L* plane (status {doc.get('status')}, "
                         f"selected {doc.get('selected_for_cfd1a')})")
    return {"x_s": float(doc["x_s_over_rt"]), "r": np.asarray(doc["r_over_rt"], float),
            "M": np.asarray(doc["M"], float), "theta": np.asarray(doc["theta_rad"], float),
            "gamma": float(doc["gamma"]), "level": doc["level"],
            "mdot_plane_over_mdot_start": doc["mdot_plane_over_mdot_start"]}


def plane_to_initial_line(r_s, M_s, th_s, x_s, n_plane, gamma):
    """Axis-first CharPoints on x = x_s at n_plane uniform r in [0, r_s[-1]]; (M, theta) by linear interpolation of the
    plane samples (np.interp), nu and mu from M, compat_plus/minus = theta +/- nu."""
    from lrekit.components.nozzle.solvers.moc import CharPoint
    from lrekit.core.gas_dynamics import mach_angle, prandtl_meyer
    r_s, M_s, th_s = (np.asarray(a, float) for a in (r_s, M_s, th_s))
    if r_s[0] != 0.0 or not np.all(np.diff(r_s) > 0.0):
        raise ValueError("plane radii must start at 0 and increase strictly")
    if n_plane < 3:
        raise ValueError("n_plane must be >= 3")
    r = np.linspace(0.0, float(r_s[-1]), int(n_plane))
    M, th = np.interp(r, r_s, M_s), np.interp(r, r_s, th_s)
    if not np.all(M > 1.0):
        raise ValueError(f"plane not supersonic: min M {M.min():.6g}")
    pts = []
    for ri, Mi, ti in zip(r, M, th):
        nu = prandtl_meyer(float(Mi), gamma)
        pts.append(CharPoint(x=float(x_s), r=float(ri), theta=float(ti), M=float(Mi), nu=nu, mu=mach_angle(float(Mi)),
                             compat_plus=float(ti) + nu, compat_minus=float(ti) - nu))
    return pts


def spacelike_check(pts):
    """Each segment of the initial line must lie outside the local Mach cone at both of its ends: margin = (angle
    between the unoriented segment and the flow direction, in [0, 90] deg) - mu. Spacelike iff the min margin > 0."""
    x, r = np.array([p.x for p in pts]), np.array([p.r for p in pts])
    th, mu = np.array([p.theta for p in pts]), np.array([p.mu for p in pts])
    dx, dr = np.diff(x), np.diff(r)
    if np.any(np.hypot(dx, dr) == 0.0):
        return {"spacelike": False, "reason": "zero-length segment", "min_margin_deg": None}
    phi = np.arctan2(dr, dx)
    m = []
    for sl in (slice(None, -1), slice(1, None)):
        d = np.abs(np.angle(np.exp(1j * (phi - th[sl]))))
        m.append(np.degrees(np.minimum(d, math.pi - d) - mu[sl]))
    m = np.minimum(m[0], m[1])
    k = int(np.argmin(m))
    return {"spacelike": bool(m[k] > 0.0), "min_margin_deg": float(m[k]), "at_segment": k,
            "at_r": [float(r[k]), float(r[k + 1])], "n_segments": int(m.size)}


def gate_decision(values, ref, tol=GATE_TOL):
    """Pre-registered self-consistency gate (a)."""
    d = {"cf_rel": abs(values["cf_vac"] - ref["cf_vac"]) / abs(ref["cf_vac"]),
         "mdot_rel": abs(values["mdot_exit"] - ref["mdot_exit"]) / abs(ref["mdot_exit"]),
         "mbar_abs": abs(values["exit_mbar"] - ref["exit_mbar"])}
    ok = {k: bool(d[k] <= tol[k]) for k in d}
    return {"differences": d, "tolerances": dict(tol), "within": ok, "status": "PASS" if all(ok.values()) else "FAIL",
            "signed": {"cf": values["cf_vac"] - ref["cf_vac"], "mdot": values["mdot_exit"] - ref["mdot_exit"],
                       "mbar": values["exit_mbar"] - ref["exit_mbar"]}}


def d7_status(gate, cf_gci):
    """PASS iff gate (a) passes and the three finest completed levels give an AVAILABLE C_F,vac GCI (rev2.1)."""
    if gate is None or gate.get("status") == "UNAVAILABLE":
        return "UNAVAILABLE"
    if gate["status"] != "PASS":
        return "FAIL"
    return "PASS" if (cf_gci or {}).get("status") == "AVAILABLE" else "FAIL"


def level_values(net, gamma, x_exit):
    from lrekit.components.nozzle.solvers.bounded import crop_to_exit_plane, exit_plane_mass_flow
    from tests.experiments.nozzle.moc_ext_e07_forward_replay import exit_plane_cf
    from tests.experiments.nozzle.moc_ext_r2_d2_exit_plane_mach import exit_plane_integrals
    samples = crop_to_exit_plane(net, x_exit)
    cf, ex = exit_plane_cf(samples, gamma)
    mdot = float(exit_plane_mass_flow(samples, gamma))
    r, M, th = np.asarray(ex["r"]), np.asarray(ex["M"]), np.asarray(ex["theta"])
    integ = exit_plane_integrals(r, M, th, gamma)
    wx = np.array([row[0].x for row in net.rows[1:]])
    wM = np.array([row[0].M for row in net.rows[1:]])
    o = np.argsort(wx)
    r_E = float(r.max())
    vals = {"cf_vac": cf, "cf_vac_recomputed": integ["cf_vac"], "mdot_exit": mdot, "mdot_exit_recomputed": integ["mdot"],
            "mdot_start": float(net.massflow[0]), "mdot_exit_rel_to_start": (mdot - net.massflow[0]) / net.massflow[0],
            "exit_mbar": integ["mbar"],
            "wall_M": {f"{x:g}": float(np.interp(x, wx[o], wM[o])) for x in WALL_X},
            "exit_M": {f"{f:g}": float(np.interp(f * r_E, r, M)) for f in EXIT_R_FRAC}, "r_E": r_E,
            "n_exit_samples": int(r.size)}
    return vals, ex


def row_last_nodes(net, k=8):
    """Last node of the first k rows (the axis closure, or the first node beyond x_exit of an exit-truncated row)."""
    out = []
    for j, row in enumerate(net.rows[:k]):
        p = row[-1]
        out.append({"row": j, "x": float(p.x), "r": float(p.r), "M": float(p.M), "n_points": len(row),
                    "on_axis": bool(abs(p.r) <= 1e-12), "exit_truncated": bool(net.exit_truncated[j])})
    return out


def child(label, n_plane, dth, plane_file, out_json):
    from lrekit.components.nozzle.solvers.nasa import ArcWall
    from tests.experiments.nozzle.moc_ext_e07_forward_replay import bell_nodes_from_solution
    from tests.experiments.nozzle.moc_ext_e07b_exit_limited_replay import (MASS_TOL, X_EXIT, dod_margins, make_wall,
                                                                           march_limited)
    t0 = time.time()
    sol = C.load_solution("refined")
    kernel = sol.construction_diagnostics["bde_artifacts"]["kernel"]
    theta_B, theta_E = float(kernel.theta_B), float(sol.theta_E)
    xb, rb, _ = bell_nodes_from_solution(sol, ArcWall(1.0, 0.382, theta_B))
    del sol
    arc, _, wall = make_wall(theta_B, xb, rb, theta_E)
    pl = load_plane(plane_file)
    g = pl["gamma"]
    start = plane_to_initial_line(pl["r"], pl["M"], pl["theta"], pl["x_s"], n_plane, g)
    sl = spacelike_check(start)
    res = {"label": label, "n_plane": n_plane, "dtheta_deg": dth, "x_s": pl["x_s"], "gamma": g, "spacelike": sl,
           "x_B": float(arc.x_end), "r_wall_at_x_s": float(wall.r(pl["x_s"])),
           "theta_wall_at_x_s_deg": math.degrees(float(wall.theta(pl["x_s"]))),
           "initial_line": {"r_top": start[-1].r, "theta_top_deg": math.degrees(start[-1].theta), "M_axis": start[0].M,
                            "M_top": start[-1].M, "min_M": min(p.M for p in start)}}
    arrays = {"init_r": [p.r for p in start], "init_M": [p.M for p in start], "init_theta": [p.theta for p in start]}
    if not sl["spacelike"]:
        res.update({"complete": False, "stop_reason": "initial line not spacelike", "harness_rejected": True})
    else:
        t1 = time.time()
        try:
            net = march_limited(start, wall, g, arc=arc, dtheta_limit=math.radians(dth), mass_tol=MASS_TOL,
                                on_invalid="stop", x_exit=X_EXIT, max_rrcs=MAX_RRCS)
        except Exception as exc:
            net = None
            res.update({"complete": False, "stop_reason": f"harness exception {type(exc).__name__}: {exc}",
                        "harness_rejected": True})
        if net is not None:
            lens = [len(row) for row in net.rows]
            res.update({"complete": bool(net.complete), "stop_reason": net.stop_reason, "n_rows": net.n_rows,
                        "harness_rejected": not net.complete, "march_wall_time_s": time.time() - t1,
                        "fold_location": net.fold_location, "limited_stats": net.limited_stats,
                        "containment_violations": net.containment_violations, "truncated_rows": net.truncated_rows,
                        "n_refined": net.n_refined, "mdot_initial_line": float(net.massflow[0]),
                        "max_abs_mdot_rel_err_checked_rows": float(np.nanmax(np.abs(net.mdot_rel_err))),
                        "row_length": {"min": min(lens), "max": max(lens), "first": lens[0], "last": lens[-1]},
                        "row_last_nodes": row_last_nodes(net),
                        "capacity": {"max_rrcs": MAX_RRCS, "n_rows": net.n_rows, "margin_rows": MAX_RRCS - net.n_rows,
                                     "capacity_reached": net.stop_reason == "max_rrcs"}})
            arrays.update({"wall_x": [row[0].x for row in net.rows[1:]], "wall_M": [row[0].M for row in net.rows[1:]],
                           "axis_x": [row[-1].x for row in net.rows if abs(row[-1].r) <= 1e-12],
                           "axis_M": [row[-1].M for row in net.rows if abs(row[-1].r) <= 1e-12]})
            if net.complete:
                vals, ex = level_values(net, g, X_EXIT)
                res["values"] = vals
                res["dod_margins"] = dod_margins(net, X_EXIT)
                arrays.update({"exit_r": ex["r"], "exit_M": ex["M"], "exit_theta": ex["theta"]})
    np.savez_compressed(r2_dir("r2_d7") / f"level_{label}.npz", **{k: np.asarray(v, float) for k, v in arrays.items()})
    res["child_wall_time_s"] = time.time() - t0
    with open(out_json, "w") as f:
        json.dump(C.jsonable(res), f, indent=1)


def run_level(label, n, dth, plane_file, timeout):
    out = r2_dir("r2_d7") / f"_child_{label}.json"
    base = {"label": label, "n_plane": n, "dtheta_deg": dth, "hard_timeout_s": timeout}
    if timeout <= 0:
        return base | {"status": "FAIL-TIMEOUT", "reason": "no time left in the 1680 s budget", "wall_time_s": 0.0}
    cmd = [sys.executable, "-m", "tests.experiments.nozzle.moc_ext_r2_d7_plane_restart", "--child", label, str(n),
           str(dth), str(plane_file), str(out)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=C.REPO, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        return base | {"status": "FAIL-TIMEOUT", "reason": "killed by the hard timeout", "wall_time_s": time.time() - t0}
    wt = time.time() - t0
    if p.returncode != 0 or not out.exists():
        return base | {"status": "FAIL", "reason": f"child exit {p.returncode}: {p.stderr[-1500:]}", "wall_time_s": wt}
    res = json.load(open(out))
    out.unlink()
    res.update(base)
    res["wall_time_s"] = wt
    res["status"] = "COMPLETE" if res["complete"] else "UNAVAILABLE"
    if not res["complete"]:
        res["reason"] = f"harness cannot march from the plane: {res['stop_reason']}"
    return res


def reference_level():
    """Level-L* net exit functionals: the D5 ladder level with the D6 L* (n_start, dtheta), same harness call; plus the
    D6 L* net summary the plane was sampled from (None where absent)."""
    from tests.experiments.nozzle.moc_ext_r2_d6_inflow_plane import level_tag
    d6 = json.load(open(D6_DIR / "result.json"))
    ls = d6["L_star"]
    d5 = json.load(open(D5_RESULT))
    lv = next((v for v in d5["metrics"]["levels"]
               if v["n_start"] == ls["n_start"] and v["dtheta_kernel_deg"] == ls["dtheta_kernel_deg"]), None)
    d6net = (d6["metrics"]["nozzleB"].get(level_tag(ls["n_start"], ls["dtheta_kernel_deg"])) or {}).get("net")
    return ls, lv, d6net


def dataset_check(ls, lv, d6net, plane_level):
    """Plane file, D6 net and D5 reference level must be one MOC data set (policy cfd1a_matching: level L*): same
    (n_start, dtheta_kernel_deg), D5 level complete, same row count and same start-line mass flow."""
    key = (ls["n_start"], ls["dtheta_kernel_deg"])
    lv, d6net, pll = lv or {}, d6net or {}, plane_level or {}
    checks = {"d5_level_is_L_star": (lv.get("n_start"), lv.get("dtheta_kernel_deg")) == key,
              "d5_level_complete": lv.get("status") == "COMPLETE",
              "plane_level_is_L_star": (pll.get("n_start"), pll.get("dtheta_kernel_deg")) == key,
              "n_rows": d6net.get("n_rows") is not None and d6net.get("n_rows") == lv.get("n_rows"),
              "mdot_start": (d6net.get("mdot_start") is not None
                             and d6net.get("mdot_start") == (lv.get("values") or {}).get("mdot_start"))}
    failed = [k for k, v in checks.items() if not v]
    return {"consistent": not failed, "checks": checks, "failed": failed}


def raw_sequences(levels):
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    keys = {"cf_vac": lambda v: v["values"]["cf_vac"], "mdot_exit": lambda v: v["values"]["mdot_exit"],
            "exit_mbar": lambda v: v["values"]["exit_mbar"]}
    seq = {"labels": [v["label"] for v in done]}
    for k, fn in keys.items():
        vals = [fn(v) for v in done]
        diffs = list(np.diff(vals))
        seq[k] = {"values": vals, "successive_differences": diffs,
                  "raw_monotone": bool(len(diffs) >= 2 and (all(d > 0 for d in diffs) or all(d < 0 for d in diffs)))}
    return seq


def ladder_gcis(levels, tol, gamma):
    from tests.experiments.nozzle.moc_ext_r2_d4_thrust_mass_pair import mdot_1d_ideal
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    h = [v["dtheta_deg"] for v in done]
    m1d = mdot_1d_ideal(gamma)
    series = {"cf_vac": ("cf_vac", [v["values"]["cf_vac"] for v in done]),
              "mdot_exit_over_mdot_1d": ("mdot", [v["values"]["mdot_exit"] / m1d for v in done]),
              "exit_mbar": ("exit_mbar", [v["values"]["exit_mbar"] for v in done])}
    series.update({f"wall_M_x{x:g}": ("mach_sample", [v["values"]["wall_M"][f"{x:g}"] for v in done]) for x in WALL_X})
    series.update({f"exit_M_rfrac{f:g}": ("mach_sample", [v["values"]["exit_M"][f"{f:g}"] for v in done])
                   for f in EXIT_R_FRAC})
    return {k: ladder_gci(f, h, obs, tol) for k, (obs, f) in series.items()}


def _alarm(*_):
    raise TimeoutError("R2-D7 backstop alarm")


def main():
    from tests.experiments.nozzle import moc_ext_cfd_uncertainty as U
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(TOTAL_LIMIT_S) + 90)
    ls, ref_lv, d6net = reference_level()
    pfile = plane_path(ls["n_start"], ls["dtheta_kernel_deg"])
    pl, plane_error = None, None
    try:
        pl = load_plane(pfile)
    except ValueError as exc:
        plane_error = str(exc)
    chk = dataset_check(ls, ref_lv, d6net, None if pl is None else pl["level"])
    ref = {"d5_level": (ref_lv or {}).get("label"), "d6_net_equals_d5_level": {k: chk["checks"][k] for k in
                                                                                ("n_rows", "mdot_start")},
           "dataset_check": chk, "values": (ref_lv or {}).get("values")}
    by = {lab: (n, d) for lab, n, d in LADDER}
    levels, proj, gate, ladder_note = [], None, None, None
    if pl is None or not chk["consistent"]:
        gate = {"status": "UNAVAILABLE", "refused": True,
                "reason": "inputs refused before any march: plane and reference are not one MOC data set (level L*); "
                          f"failed {chk['failed']}" + (f"; {plane_error}" if plane_error else "")}
        ladder_note = "(b) not run: inputs refused"
        print("R2-D7 refused:", gate["reason"], flush=True)
    else:
        gate_run = run_level(GATE_LABEL, *by[GATE_LABEL], pfile, child_timeout(time.time() - t0))
        print(GATE_LABEL, gate_run["status"], gate_run.get("stop_reason"), gate_run.get("n_rows"),
              round(gate_run["wall_time_s"], 1), gate_run.get("values", {}).get("cf_vac"), flush=True)
        if gate_run["status"] == "COMPLETE":
            gate = gate_decision(gate_run["values"], ref["values"])
        elif gate_run["status"] == "FAIL-TIMEOUT":
            gate = {"status": "FAIL-TIMEOUT", "reason": gate_run["reason"]}
        else:
            gate = {"status": "UNAVAILABLE", "reason": gate_run.get("reason")}
    if gate["status"] == "PASS":
        for label, n, dth in LADDER:
            if label == GATE_LABEL:
                levels.append(gate_run)
                continue
            if label == "R4":
                t = {v["label"]: v["wall_time_s"] for v in levels if v.get("status") == "COMPLETE"}
                if all(k in t for k in ("R1", "R2", "R3")):
                    proj = project_l4(t["R1"], t["R2"], t["R3"])
                if proj is None or not proj["run_L4"]:
                    levels.append({"label": label, "n_plane": n, "dtheta_deg": dth, "status": "NOT_RUN",
                                   "reason": "projection rule not met" if proj else "projection unavailable"})
                    break
            v = run_level(label, n, dth, pfile, child_timeout(time.time() - t0))
            levels.append(v)
            print(label, v["status"], v.get("stop_reason"), v.get("n_rows"), round(v["wall_time_s"], 1),
                  v.get("values", {}).get("cf_vac"), flush=True)
    elif not gate.get("refused"):
        levels.append(gate_run)
        ladder_note = "(b) not run: gate (a) did not pass"
    probe = None
    if gate["status"] == "UNAVAILABLE" and not gate.get("refused"):
        probe = {}
        for label, n, dth in LADDER:
            if label != GATE_LABEL:
                v = run_level(label, n, dth, pfile, child_timeout(time.time() - t0))
                probe[label] = {k: v.get(k) for k in ("n_plane", "dtheta_deg", "status", "stop_reason", "n_rows",
                                                      "fold_location", "row_last_nodes", "wall_time_s")}
                print("probe", label, v["status"], v.get("stop_reason"), v.get("n_rows"), flush=True)
    total = time.time() - t0
    signal.alarm(0)
    tols = corrector_tolerances()
    tol = iteration_tolerance(tols)
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    gcis = ladder_gcis(levels, tol, pl["gamma"]) if (gate["status"] == "PASS" and len(done) >= 3) else None
    cf_gci = (gcis or {}).get("cf_vac")
    status = d7_status(gate, cf_gci)
    figs = make_figure(levels, ref_lv, pl) if done else []
    result = {
        "status": status,
        "status_rule": "PASS iff gate (a) passes and the three finest completed levels give an AVAILABLE C_F,vac GCI "
                       "(rev2.1); FAIL with measured values if (a) fails; UNAVAILABLE with the stop reason if the "
                       "harness cannot march from the plane",
        "input_guard": "before any march: the plane must load as the PASS, selected_for_cfd1a L* plane, and plane, D6 "
                       "net and D5 reference level must be one MOC data set (dataset_check); otherwise UNAVAILABLE "
                       "(refused) with the failed checks and no level run",
        "evidence_class": "numerical verification (code-to-code); not benchmark agreement or validation",
        "labels": ["DIAGNOSTIC", "opt-in restart from the D6 L* plane; E07b harness unchanged"],
        "hypotheses": {
            "D7a": {"criterion": "restart (129 plane points, dtheta 0.03125 deg) reproduces the level-L* net exit "
                                 "functionals: |dC_F,vac|/C_F <= 1e-4, |dmdot_exit|/mdot <= 1e-4, |dMbar_E| <= 5e-4",
                    "result": gate["status"], "detail": gate},
            "D7b": {"criterion": "ladder (33, 0.125), (65, 0.0625), (129, 0.03125), (257, 0.015625 under the D5 time "
                                 "guard); AVAILABLE C_F,vac GCI from the three finest completed levels (rev2.1)",
                    "result": None if gcis is None else cf_gci["status"], "note": ladder_note,
                    "levels": {v["label"]: v["status"] for v in levels},
                    "cf_gci": None if cf_gci is None else {k: cf_gci.get(k) for k in (
                        "status", "reason", "p_fine_triplet", "U_abs", "U_rel", "p_triplets", "triplet_status",
                        "order_stable", "spread_p", "agree_eligible", "order_reason")}},
            "time": {"criterion": "D5 guard: each level in a child with hard timeout 1680 s - elapsed; R4 iff "
                                  f"t1 + t2 + t3 + t3 (t3/t2) <= {PROJECTION_LIMIT_S:g} s; total <= 30 min",
                     "total_runtime_s": total, "projection": proj},
        },
        "reference": {"L_star": ls, **ref, "source": C.rel(D5_RESULT)},
        "plane": {"file": C.rel(pfile), "load_error": plane_error} if pl is None else {
            "file": C.rel(pfile), "x_s": pl["x_s"], "n_samples": int(pl["r"].size), "r_top": float(pl["r"][-1]),
            "level": pl["level"], "mdot_plane_over_mdot_start": pl["mdot_plane_over_mdot_start"]},
        "gci": None if gcis is None else {"policy_version": U.POLICY_VERSION, "policy_sha256": U.POLICY_SHA256,
                                          "module_sha256": C.sha256(UNC_SCRIPT),
                                          "h_definition": "h = dtheta_deg (n_plane - 1 = 4/dtheta, r21 = r32 = 2)",
                                          "iteration_error_source": f"max harness corrector conv_tol {tol:g} "
                                                                    "(relative) x max|f| per observable",
                                          "plane_data": "held fixed (L* plane file); restart-ladder GCI only",
                                          "observables": gcis},
        "configuration": {
            "harness": "moc_ext_e07b_exit_limited_replay.march_limited (x_exit 2.94, mass_tol 0.02, on_invalid 'stop', "
                       f"max_rrcs {MAX_RRCS}), arc passed as in replay_wall_limited (inactive: x_s > x_B)",
            "wall": "arc(Rt 1, Rd 0.382, theta_B) + SplineWall through the refined (48/64) BVP wall nodes",
            "initial_line": "n_plane uniform r in [0, r_top] on x = x_s, r_top = plane r[-1] (net wall chord, not moved "
                            "to the spline wall); (M, theta) linear interpolation of the plane samples; axis-first",
            "spacelike_check": "per segment, angle between segment and flow direction (folded to [0, 90] deg) minus "
                               "mu at both ends > 0",
            "ladder": [list(x) for x in LADDER], "gate_level": GATE_LABEL, "gate_tolerances": GATE_TOL,
            "gate_level_reused_in_ladder": "the (129, 0.03125) gate run is the R3 ladder level (identical inputs)",
            "iteration_error_source": tols,
        },
        "metrics": {"levels": levels, "raw_sequences": raw_sequences(levels)},
        "descriptive_not_criteria": {
            "other_levels_probe": probe,
            "probe_note": "run only because the gate level could not march; the other ladder resolutions with the same "
                          "plane, to show whether the stop depends on resolution; not part of (b), not used for any "
                          "status" if probe is not None else None,
            "row_structure": "march_limited builds each row as a C- from a new wall point whose i-th node lies on the "
                             "C+ of node i+1 of the previous row and closes on the axis; the initial line is row 0. "
                             "The KL start line is close to a C- (wall end x = 0, axis end x = 0.545); a line x = x_s is "
                             "not, so row 1 must cross every initial-line C+ before it can close on the axis."},
        "figures": figs,
        "not_established": "MOC error upstream of x_s (shared by the plane and the compared value; policy "
                           "cfd1a_matching); plane-interpolation error at fixed plane data; OpenFOAM acceptance "
                           "(PENDING CFD0); physical validity.",
    }
    inputs = {pfile: None, D5_RESULT: None, D6_DIR / "result.json": None, C.PKL["refined"]: None}
    out = write_result("r2_d7", __file__, t0, inputs, result,
                       extra_scripts=[E07B_SCRIPT, C.REPO / "tests/experiments/nozzle/moc_ext_e07_forward_replay.py",
                                      C.REPO / "tests/experiments/nozzle/moc_ext_r2_d2_exit_plane_mach.py",
                                      C.REPO / "tests/experiments/nozzle/moc_ext_r2_d4_thrust_mass_pair.py",
                                      C.REPO / "tests/experiments/nozzle/moc_ext_r2_d5_fixed_wall_ladder.py",
                                      C.REPO / "tests/experiments/nozzle/moc_ext_r2_d6_inflow_plane.py", UNC_SCRIPT])
    print("R2-D7", out["status"], gate["status"], round(total, 1))
    return out


def make_figure(levels, ref_lv, pl):
    plt = C.setup_style()
    from matplotlib.gridspec import GridSpec
    d = r2_dir("r2_d7")
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    data = {v["label"]: dict(np.load(d / f"level_{v['label']}.npz")) for v in done}
    refd = dict(np.load(C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B3/r2_d5" /
                        f"level_{ref_lv['label']}.npz"))
    col = {"R1": C.COLORS["muted"], "R2": C.COLORS["teal"], "R3": C.COLORS["accent"], "R4": C.COLORS["ink"]}
    fig = plt.figure(figsize=(C.FULL_W, 2.9))
    gs = GridSpec(1, 2, figure=fig, wspace=0.42, left=0.1, right=0.98, top=0.93, bottom=0.17)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(pl["r"], pl["M"], color=C.COLORS["muted"], lw=1.6, label="plane (2001 samples)")
    for v in done:
        a = data[v["label"]]
        ax.plot(a["init_r"], a["init_M"], color=col[v["label"]], lw=0.8, label=f"{v['label']} initial line")
    ax.set_xlabel(f"r / R$_t$ at x = {pl['x_s']:g} R$_t$ (–)")
    ax.set_ylabel("Mach number (–)")
    ax.legend(loc="best", fontsize=6.0)
    C.panel_label(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    rr, Mr = refd["exit_r"], refd["exit_M"]
    for v in done:
        a = data[v["label"]]
        ax.plot(a["exit_r"], a["exit_M"] - np.interp(a["exit_r"], rr, Mr), color=col[v["label"]], lw=0.9,
                label=f"{v['label']} − L* net")
    ax.axhline(0, color=C.COLORS["muted"], lw=0.5)
    ax.set_xlabel("r / R$_t$ at x = 2.94 R$_t$ (–)")
    ax.set_ylabel("exit-plane ΔM, restart − L* (–)")
    ax.legend(loc="best", fontsize=6.0)
    C.panel_label(ax, "b")
    for a in fig.axes:
        a.grid(True)
    return [C.save_figure(fig, d, "r2_plane_restart")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=5, metavar=("LABEL", "N", "DTH", "PLANE", "OUT"))
    a = ap.parse_args()
    if a.child:
        child(a.child[0], int(a.child[1]), float(a.child[2]), a.child[3], a.child[4])
    else:
        main()
