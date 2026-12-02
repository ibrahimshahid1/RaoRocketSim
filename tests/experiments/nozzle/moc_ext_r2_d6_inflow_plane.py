"""R2-D6 (numerical verification): supersonic inflow plane x = x_s sampled from the forward MOC net (moc_inflow_plane.v1).

Opt-in rev2 diagnostic (work package B3). Nozzle-B: E07b exit-limited harness on the accepted 48/64 wall with the
production KL start line. TOP: the E10 path (solve_flowfield on the 80 % Bezier bell). Each net runs in a child process
with a hard timeout; the plane is sampled by linear interpolation on the characteristic-cell triangulation of the net.
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d6_inflow_plane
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

SCHEMA = "raosim.moc_ext.moc_inflow_plane.v1"
LEVELS = ((64, 0.0625), (128, 0.03125))
L_STAR_ORDER = ((128, 0.03125), (64, 0.0625))
N_SAMPLES = 2001
X_GRID = 0.01
M_MIN = 1.10
MARGIN_MIN_DEG = 5.0
MDOT_TOL = 1e-3
BARY_TOL = 1e-12
CHILD_TIMEOUT_S = 900
TOTAL_LIMIT_S = 1680
TOP = {"Rt": 0.02, "eps": 10.0, "gamma": 1.2, "length_pct": 80.0, "mass_tol": 0.05, "on_invalid": "refine"}
E07B_SCRIPT = C.REPO / "tests/experiments/nozzle/moc_ext_e07b_exit_limited_replay.py"
E10_SCRIPT = C.REPO / "tests/experiments/nozzle/moc_ext_e10_top_fold_envelope.py"


def level_tag(n, dth):
    return f"n{n}_dt{str(dth).replace('.', 'p')}"


def ladder_triangles(m, k):
    """Triangulate the strip between chains P[0..m] and N[0..k] (P[0]-N[0] and P[m]-N[k] are edges).
    Returns triangles as tuples of ('p'|'n', index)."""
    out = []
    i = jn = 0
    while i < m or jn < k:
        if jn == k or (i < m and (i + 1) * max(k, 1) <= (jn + 1) * max(m, 1)):
            out.append((("p", i), ("p", i + 1), ("n", jn)))
            i += 1
        else:
            out.append((("p", i), ("n", jn + 1), ("n", jn)))
            jn += 1
    return out


def net_triangles(rows, parents, axis_tol=1e-12):
    """Characteristic-cell triangulation: between consecutive RRCs, split at every C+ link (parent -> child) and close
    on the axis when both rows end there. Returns vertex coordinates (T, 3, 2), (M, theta) (T, 3, 2) and the row index
    of the downstream RRC of each triangle (T,)."""
    xy, st, strip = [], [], []
    for j in range(1, len(rows)):
        prev, new = rows[j - 1], rows[j]
        links = [(0, 0)]
        for k, p in enumerate(parents[j]):
            if p is None or p.get("cplus") is None:
                continue
            jj, ii = p["cplus"]
            if jj != j - 1:
                raise ValueError(f"row {j} node {k}: C+ parent in row {jj}")
            links.append((ii, k))
        if abs(prev[-1].r) <= axis_tol and abs(new[-1].r) <= axis_tol:
            links.append((len(prev) - 1, len(new) - 1))
        for (a1, b1), (a2, b2) in zip(links, links[1:]):
            if a2 < a1 or b2 < b1:
                raise ValueError(f"row {j}: non-monotone links {(a1, b1)} -> {(a2, b2)}")
            for tri in ladder_triangles(a2 - a1, b2 - b1):
                pts = [prev[a1 + i] if s == "p" else new[b1 + i] for s, i in tri]
                xy.append([[p.x, p.r] for p in pts])
                st.append([[p.M, p.theta] for p in pts])
                strip.append(j)
    return np.asarray(xy, float), np.asarray(st, float), np.asarray(strip, int)


def sample_vertical_line(tri_xy, tri_st, x_s, r, tol=BARY_TOL):
    """Linear (barycentric) interpolation of (M, theta) at points (x_s, r). Returns values, found mask, the number of
    containing triangles, the max M spread among them (continuity across shared edges) and the triangle used."""
    xmin, xmax = tri_xy[:, :, 0].min(1), tri_xy[:, :, 0].max(1)
    cand = np.where((xmin <= x_s) & (xmax >= x_s))[0]
    n = r.size
    val = np.full((n, 2), np.nan)
    used = np.full(n, -1)
    hits = np.zeros(n, int)
    mlo, mhi = np.full(n, np.inf), np.full(n, -np.inf)
    for c0 in range(0, cand.size, 1500):
        idx = cand[c0:c0 + 1500]
        a, b, c = tri_xy[idx, 0], tri_xy[idx, 1], tri_xy[idx, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        good = np.abs(det) > 0.0
        idx, a, b, c, det = idx[good], a[good], b[good], c[good], det[good]
        px = x_s - a[:, 0]
        py = r[None, :] - a[:, 1][:, None]
        l1 = ((c[:, 1] - a[:, 1])[:, None] * px[:, None] - (c[:, 0] - a[:, 0])[:, None] * py) / det[:, None]
        l2 = (-(b[:, 1] - a[:, 1])[:, None] * px[:, None] + (b[:, 0] - a[:, 0])[:, None] * py) / det[:, None]
        l0 = 1.0 - l1 - l2
        inside = (l0 >= -tol) & (l1 >= -tol) & (l2 >= -tol)
        if not inside.any():
            continue
        s = tri_st[idx]
        Mi = l0 * s[:, 0, 0][:, None] + l1 * s[:, 1, 0][:, None] + l2 * s[:, 2, 0][:, None]
        Ti = l0 * s[:, 0, 1][:, None] + l1 * s[:, 1, 1][:, None] + l2 * s[:, 2, 1][:, None]
        hits += inside.sum(0)
        mlo = np.minimum(mlo, np.where(inside, Mi, np.inf).min(0))
        mhi = np.maximum(mhi, np.where(inside, Mi, -np.inf).max(0))
        first = inside.argmax(0)
        newly = inside.any(0) & np.isnan(val[:, 0])
        cols = np.where(newly)[0]
        val[cols, 0] = Mi[first[cols], cols]
        val[cols, 1] = Ti[first[cols], cols]
        used[cols] = idx[first[cols]]
    found = ~np.isnan(val[:, 0])
    spread = float(np.max(mhi[found] - mlo[found])) if found.any() else float("nan")
    return val, found, hits, spread, used


def spacelike_margin_deg(M, theta):
    """90 deg - |theta| - mu: positive margin means both characteristic directions point downstream (u_x > a)."""
    M = np.asarray(M, float)
    return 90.0 - np.degrees(np.abs(np.asarray(theta, float))) - np.degrees(np.arcsin(1.0 / np.maximum(M, 1.0)))


def plane_states(M, theta, g):
    M, th = np.asarray(M, float), np.asarray(theta, float)
    T = 1.0 / (1.0 + 0.5 * (g - 1.0) * M * M)
    p, rho = T ** (g / (g - 1.0)), T ** (1.0 / (g - 1.0))
    q = M * np.sqrt(T)
    return {"p_over_p0": p, "T_over_T0": T, "rho_over_rho0": rho, "u_over_a0": q * np.cos(th),
            "v_over_a0": q * np.sin(th)}


def plane_mdot(r, M, theta, g):
    """2 pi int rho u r dr in rho0 sqrt(R T0) Rt^2 units (BoundedNet.massflow convention)."""
    s = plane_states(M, theta, g)
    return float(2.0 * math.pi * np.trapezoid(s["rho_over_rho0"] * s["u_over_a0"] * math.sqrt(g) * r, r))


def scan_plane(tri_xy, tri_st, wall_x, wall_r, x_lo, x_hi, n=N_SAMPLES):
    """Smallest x on the 0.01 grid in [x_lo, x_hi] with full coverage, min M >= 1.10 and spacelike margin >= 5 deg."""
    k0, k1 = math.ceil(x_lo / X_GRID - 1e-9), math.floor(x_hi / X_GRID + 1e-9)
    scan = []
    for k in range(k0, k1 + 1):
        x = round(k * X_GRID, 10)
        r_top = float(np.interp(x, wall_x, wall_r))
        r = np.linspace(0.0, r_top, n)
        val, found, hits, spread, used = sample_vertical_line(tri_xy, tri_st, x, r)
        cov = float(found.mean())
        rec = {"x": x, "coverage": cov}
        if cov == 1.0:
            mg = spacelike_margin_deg(val[:, 0], val[:, 1])
            rec.update({"min_M": float(val[:, 0].min()), "min_margin_deg": float(mg.min())})
        scan.append(rec)
        if cov == 1.0 and rec["min_M"] >= M_MIN and rec["min_margin_deg"] >= MARGIN_MIN_DEG:
            return x, r, val, hits, spread, used, scan
    return None, None, None, None, None, None, scan


def build_plane(case, rows, parents, wall_x, wall_r, x_lo, x_hi, mdot_start, g, scale=1.0):
    """Everything in Rt units (coordinates / scale, mdot_start / scale^2)."""
    t0 = time.time()
    tri_xy, tri_st, strip = net_triangles(rows, parents)
    tri_xy = tri_xy / scale
    area = 0.5 * ((tri_xy[:, 1, 0] - tri_xy[:, 0, 0]) * (tri_xy[:, 2, 1] - tri_xy[:, 0, 1])
                  - (tri_xy[:, 2, 0] - tri_xy[:, 0, 0]) * (tri_xy[:, 1, 1] - tri_xy[:, 0, 1]))
    inner = tri_xy[:, :, 0].max(1) <= x_hi + 0.5
    nz = area[inner & (area != 0.0)]
    orient = float(np.sign(np.median(nz))) if nz.size else 0.0
    rev = inner & (orient * area < 0)
    tri_info = {"n_triangles": int(len(tri_xy)), "orientation": orient,
                "n_reversed_upstream_of_x_hi_plus_0p5": int(rev.sum()),
                "n_degenerate_upstream_of_x_hi_plus_0p5": int(np.sum(inner & (area == 0.0))),
                "reversed_by_strip": {str(int(k)): int(v) for k, v in zip(*np.unique(strip[rev], return_counts=True))},
                "reversed_x_range": ([float(tri_xy[rev, :, 0].min()), float(tri_xy[rev, :, 0].max())]
                                     if rev.any() else None)}
    axis = [(j, rows[j][-1]) for j in range(min(len(rows), 8)) if abs(rows[j][-1].r) <= 1e-12]
    tri_info["first_axis_nodes"] = [{"row": j, "x_over_rt": float(p.x) / scale, "M": float(p.M)} for j, p in axis]
    wx, wr = np.asarray(wall_x) / scale, np.asarray(wall_r) / scale
    x_s, r, val, hits, spread, used, scan = scan_plane(tri_xy, tri_st, wx, wr, x_lo, x_hi)
    out = {"case": case, "tri": tri_info, "x_lo": x_lo, "x_hi": x_hi, "scan": scan, "scan_time_s": time.time() - t0}
    if x_s is None:
        best = max(scan, key=lambda s: (s["coverage"], s.get("min_M", 0.0)))
        out.update({"x_s": None, "best_candidate": best, "status": "FAIL",
                    "reason": "no grid x satisfies coverage = 1, min M >= 1.10 and spacelike margin >= 5 deg"})
        return out, None
    M, th = val[:, 0], val[:, 1]
    mg = spacelike_margin_deg(M, th)
    md = plane_mdot(r, M, th, g)
    ratio = md / (mdot_start / scale ** 2)
    ok = abs(ratio - 1.0) <= MDOT_TOL
    out.update({"x_s": x_s, "coverage_fraction": 1.0, "min_M": float(M.min()), "min_spacelike_margin_deg": float(mg.min()),
                "mdot_plane_over_mdot_start": ratio, "mdot_ok": ok, "status": "PASS" if ok else "FAIL",
                "max_containing_triangles": int(hits.max()), "edge_continuity_max_dM": spread,
                "r_top_chord": float(r[-1]), "theta_wall_deg": float(np.degrees(th[-1])),
                "M_axis": float(M[0]), "theta_axis_deg": float(np.degrees(th[0])),
                "descriptive_not_criteria": {
                    "n_samples_from_reversed_triangles": int(np.sum(rev[used])),
                    "strips_used": [int(strip[used].min()), int(strip[used].max())],
                    "n_samples_from_strip_1": int(np.sum(strip[used] == 1)),
                    "max_abs_dM_between_adjacent_samples": float(np.max(np.abs(np.diff(M))))}})
    return out, {"r": r, "M": M, "theta": th, "margin": mg}


def nozzle_b_net(n, dth):
    from lrekit.components.nozzle.solvers.nasa import ArcWall
    from tests.experiments.nozzle.moc_ext_e07_forward_replay import bell_nodes_from_solution
    from tests.experiments.nozzle.moc_ext_e07b_exit_limited_replay import X_EXIT, make_wall, replay_wall_limited
    sol = C.load_solution("refined")
    kernel = sol.construction_diagnostics["bde_artifacts"]["kernel"]
    theta_B, theta_E = float(kernel.theta_B), float(sol.theta_E)
    arc = ArcWall(1.0, 0.382, theta_B)
    xb, rb, _ = bell_nodes_from_solution(sol, arc)
    del sol
    rep = replay_wall_limited(theta_B, xb, rb, theta_E, n_kernel=n, dtheta_deg=dth, keep_net=True)
    net = rep.pop("net")
    info = {k: rep[k] for k in ("complete", "stop_reason", "n_rows", "mdot_start", "march_wall_time_s")}
    info.update({"x_B": float(arc.x_end), "x_E": float(X_EXIT)})
    _, _, wall = make_wall(theta_B, xb, rb, theta_E)
    return net, info, wall, 1.0, C.GAMMA


def top_net(n, dth):
    from lrekit.components.nozzle.geometry import bell_nozzle_contour
    from lrekit.components.nozzle.solvers.bounded import CompositeWall
    from lrekit.components.nozzle.solvers.moc import solve_flowfield
    from lrekit.components.nozzle.solvers.nasa import ArcWall
    from lrekit.components.nozzle.solvers.wall import SplineWall
    t = TOP
    c = bell_nozzle_contour(Rt=t["Rt"], epsilon=t["eps"], length_pct=t["length_pct"], gamma=t["gamma"],
                            theta_n_deg=None, theta_e_deg=None)
    bell = SplineWall(np.asarray(c["x_bell"]), np.asarray(c["y_bell"]),
                      slope_start=math.tan(math.radians(c["theta_n"])), slope_end=math.tan(math.radians(c["theta_e"])))
    t0 = time.time()
    res = solve_flowfield(t["Rt"], t["eps"], t["gamma"], bell, n_char=n, dtheta_limit_deg=dth,
                          mass_tol=t["mass_tol"], on_invalid=t["on_invalid"])
    net = res["net"]
    arc = ArcWall(t["Rt"], 0.382 * t["Rt"], float(bell.theta(bell.x_start)))
    info = {"complete": bool(net.complete), "stop_reason": net.stop_reason, "n_rows": net.n_rows,
            "mdot_start": float(net.massflow[0]), "march_wall_time_s": time.time() - t0,
            "fold_location_m": net.fold_location, "x_B": float(bell.x_start) / t["Rt"],
            "x_E": float(bell.x_end) / t["Rt"], "last_stored_wall_x_over_rt": float(net.rows[-1][0].x) / t["Rt"]}
    return net, info, CompositeWall(arc, bell), t["Rt"], t["gamma"]


def child(case, n, dth, out_json):
    t0 = time.time()
    net, info, wall, scale, g = (nozzle_b_net if case == "nozzleB" else top_net)(n, dth)
    wall_x = np.array([row[0].x for row in net.rows])
    wall_r = np.array([row[0].r for row in net.rows])
    res, arr = build_plane(case, net.rows, net.parents, wall_x, wall_r, info["x_B"], 0.5 * info["x_E"],
                           info["mdot_start"], g, scale)
    res["net"] = info
    res["gamma"] = g
    res["level"] = {"n_start": n, "dtheta_kernel_deg": dth}
    if arr is not None:
        res["r_wall_spline_minus_chord"] = float(wall.r(res["x_s"] * scale)) / scale - res["r_top_chord"]
        st = plane_states(arr["M"], arr["theta"], g)
        np.savez_compressed(r2_dir("r2_d6") / f"_child_{case}_{level_tag(n, dth)}.npz", r=arr["r"], M=arr["M"],
                            theta=arr["theta"], margin=arr["margin"], **st)
    res["child_wall_time_s"] = time.time() - t0
    with open(out_json, "w") as f:
        json.dump(C.jsonable(res), f, indent=1)


def write_plane(case, res, sources, selected):
    d = r2_dir("r2_d6")
    tag = level_tag(res["level"]["n_start"], res["level"]["dtheta_kernel_deg"])
    stem = f"moc_inflow_plane_{case}_{tag}"
    doc = {"schema": SCHEMA, "case": case, "status": res["status"], "source": sources, "gamma": res["gamma"],
           "level": res["level"], "selected_for_cfd1a": bool(selected)}
    if res.get("x_s") is None:
        doc.update({"x_s_over_rt": None, "reason": res.get("reason"), "best_candidate": res.get("best_candidate"),
                    "coverage_fraction": res.get("best_candidate", {}).get("coverage"),
                    "use": "must not be used by B1 for acceptance"})
    else:
        a = dict(np.load(d / f"_child_{case}_{tag}.npz"))
        doc.update({"x_s_over_rt": res["x_s"], "r_over_rt": a["r"], "M": a["M"], "theta_rad": a["theta"],
                    "p_over_p0": a["p_over_p0"], "T_over_T0": a["T_over_T0"], "u_over_a0": a["u_over_a0"],
                    "v_over_a0": a["v_over_a0"], "rho_over_rho0": a["rho_over_rho0"],
                    "mdot_plane_over_mdot_start": res["mdot_plane_over_mdot_start"], "min_M": res["min_M"],
                    "min_spacelike_margin_deg": res["min_spacelike_margin_deg"], "coverage_fraction": 1.0,
                    "sampling": f"{N_SAMPLES} uniform r in [0, r_top]; r_top = net wall chord at x_s; barycentric "
                                "linear interpolation of (M, theta) on the characteristic-cell triangulation; "
                                "isentropic constant-gamma derived states; velocities over a0",
                    "r_wall_spline_minus_chord_over_rt": res.get("r_wall_spline_minus_chord")})
        if res["status"] != "PASS":
            doc["use"] = "must not be used by B1 for acceptance"
        np.savez_compressed(d / f"{stem}.npz", **{k: a[k] for k in ("r", "M", "theta", "p_over_p0", "T_over_T0",
                                                                     "u_over_a0", "v_over_a0", "rho_over_rho0")})
        (d / f"_child_{case}_{tag}.npz").unlink()
    with open(d / f"{stem}.json", "w") as f:
        json.dump(C.jsonable(doc), f, indent=1)
    files = [d / f"{stem}.json"] + ([d / f"{stem}.npz"] if (d / f"{stem}.npz").exists() else [])
    return {C.rel(p): C.sha256(p) for p in files}


def level_difference():
    """M and theta of the two Nozzle-B planes compared on a common r/r_top grid (descriptive)."""
    d = r2_dir("r2_d6")
    f = [d / f"moc_inflow_plane_nozzleB_{level_tag(n, t)}.npz" for n, t in LEVELS]
    if not all(p.exists() for p in f):
        return None
    a, b = (dict(np.load(p)) for p in f)
    s = np.linspace(0.0, 1.0, N_SAMPLES)
    Ma, Mb = np.interp(s, a["r"] / a["r"][-1], a["M"]), np.interp(s, b["r"] / b["r"][-1], b["M"])
    ta, tb = np.interp(s, a["r"] / a["r"][-1], a["theta"]), np.interp(s, b["r"] / b["r"][-1], b["theta"])
    dM = Mb - Ma
    i = int(np.argmax(np.abs(dM)))
    out = {"pair": [level_tag(*LEVELS[0]), level_tag(*LEVELS[1])], "max_abs_dM": float(np.abs(dM).max()),
           "at_r_over_r_top": float(s[i]), "max_abs_dtheta_deg": float(np.degrees(np.abs(tb - ta)).max()),
           "dM_axis": float(dM[0])}
    for lim in (0.01, 0.05, 0.1):
        m = s >= lim
        out[f"max_abs_dM_r_over_r_top_ge_{lim:g}"] = float(np.abs(dM[m]).max())
    return out


def run_child(case, n, dth, deadline):
    d = r2_dir("r2_d6")
    out = d / f"_child_{case}_{level_tag(n, dth)}.json"
    timeout = max(1.0, min(CHILD_TIMEOUT_S, deadline - time.time()))
    t0 = time.time()
    cmd = [sys.executable, "-m", "tests.experiments.nozzle.moc_ext_r2_d6_inflow_plane", "--child", case, str(n),
           str(dth), str(out)]
    try:
        p = subprocess.run(cmd, cwd=C.REPO, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        return {"case": case, "level": {"n_start": n, "dtheta_kernel_deg": dth}, "status": "FAIL-TIMEOUT",
                "timeout_s": timeout, "wall_time_s": time.time() - t0}
    if p.returncode != 0 or not out.exists():
        return {"case": case, "level": {"n_start": n, "dtheta_kernel_deg": dth}, "status": "UNAVAILABLE",
                "reason": f"child exit {p.returncode}: {p.stderr[-1500:]}", "wall_time_s": time.time() - t0}
    res = json.load(open(out))
    out.unlink()
    res["wall_time_s"] = time.time() - t0
    return res


def _alarm(*_):
    raise TimeoutError("R2 total time limit reached")


def main():
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TOTAL_LIMIT_S + 60)
    deadline = t0 + TOTAL_LIMIT_S
    report = C.load_report()
    pkl_sha = report["artifact_sha256"]["refined_solution.pkl"]
    res = {("nozzleB", n, d): run_child("nozzleB", n, d, deadline) for n, d in LEVELS}
    for k, v in res.items():
        print(k, v.get("status"), v.get("x_s"), v.get("min_M"), v.get("min_spacelike_margin_deg"),
              v.get("mdot_plane_over_mdot_start"), round(v.get("wall_time_s", 0), 1))
    l_star = next(((n, d) for n, d in L_STAR_ORDER if res[("nozzleB", n, d)].get("status") == "PASS"), None)
    plane_files = {}
    for (case, n, d), v in res.items():
        if "x_s" not in v and v.get("status") in ("FAIL-TIMEOUT", "UNAVAILABLE"):
            continue
        src = {"wall_pickle_sha256": pkl_sha, "wall_pickle": C.rel(C.PKL["refined"]),
               "harness_script_sha256": C.sha256(E07B_SCRIPT), "harness_script": C.rel(E07B_SCRIPT),
               "harness": "moc_ext_e07b_exit_limited_replay.replay_wall_limited (exit-limited march_limited)",
               "start_line_variant": "V0 (production kliegel_levine, Ru/Rt 1.5)", "n_start": n, "dtheta_deg": d,
               "git_head": C.git_head()}
        plane_files[f"nozzleB_{level_tag(n, d)}"] = write_plane("nozzleB", v, src, l_star == (n, d))
    top = {}
    for n, d in LEVELS:
        v = run_child("top", n, d, deadline)
        top[level_tag(n, d)] = v
        print("top", n, d, v.get("status"), v.get("x_s"), v.get("best_candidate"), round(v.get("wall_time_s", 0), 1))
        if "net" in v:
            src = {"wall": "bell_nozzle_contour(Rt 0.02, eps 10, gamma 1.2, 80 %) Bezier bell + SplineWall (E10 path)",
                   "harness_script_sha256": C.sha256(E10_SCRIPT), "harness_script": C.rel(E10_SCRIPT),
                   "harness": f"lrekit solve_flowfield (march_bounded_net), mass_tol {TOP['mass_tol']}, on_invalid "
                              f"'{TOP['on_invalid']}'",
                   "start_line_variant": "V0 (production kliegel_levine, Ru/Rt 1.5)", "n_start": n, "dtheta_deg": d,
                   "git_head": C.git_head()}
            plane_files[f"top_{level_tag(n, d)}"] = write_plane("top", v, src, False)
    signal.alarm(0)
    nb = {level_tag(n, d): res[("nozzleB", n, d)] for n, d in LEVELS}
    status = "PASS" if l_star is not None and all(v.get("status") == "PASS" for v in nb.values()) else (
        "PARTIAL" if l_star is not None else "FAIL")
    by_case = {"nozzleB": status, "top": "FAIL" if all(v.get("status") == "FAIL" for v in top.values()) else
               ("PASS" if all(v.get("status") == "PASS" for v in top.values()) else "MIXED")}
    l2l = level_difference()
    result = {
        "status": status,
        "status_scope": "Nozzle-B (the CFD1a case); TOP reported separately in status_by_case",
        "status_by_case": by_case,
        "evidence_class": "numerical verification (code-to-code); not benchmark agreement or validation",
        "labels": ["DIAGNOSTIC", "opt-in harness variant (E07b), production march untouched"],
        "descriptive_not_criteria": {
            "level_to_level_plane_difference": l2l,
            "near_axis_note": "x_s lies just downstream of the start-line axis point; the first strip (start line to "
                              "RRC 1) holds reversed triangles and the first RRC's axis closure jumps in Mach "
                              "(tri.first_axis_nodes); no plane sample is taken from a reversed triangle, but the "
                              "near-axis plane values differ between the two levels (level_to_level_plane_difference). "
                              "Reported, not a gate (the pre-registered D6 criteria do not test it)."},
        "hypotheses": {"D6": {"criterion": "PASS iff x_s exists, coverage = 1, min M >= 1.10, spacelike margin >= 5 "
                                           "deg and |mdot_plane/mdot_start - 1| <= 1e-3 (per level)",
                              "nozzleB": {k: v.get("status") for k, v in nb.items()},
                              "top": {k: v.get("status") for k, v in top.items()}}},
        "L_star": None if l_star is None else {"n_start": l_star[0], "dtheta_kernel_deg": l_star[1]},
        "configuration": {
            "x_s_rule": "smallest x on a 0.01 Rt grid in [x_B, x_E/2] with the plane fully inside the net "
                        "triangulation, min M >= 1.10 and min(90 deg - |theta| - mu) >= 5 deg",
            "triangulation": "between consecutive RRCs, cells split at every C+ parent link (parents of the net), "
                             "ladder-triangulated, closed on the axis when both rows end there; barycentric "
                             f"containment tolerance {BARY_TOL}",
            "samples": N_SAMPLES, "levels": [list(x) for x in LEVELS], "child_timeout_s": CHILD_TIMEOUT_S,
            "top": TOP},
        "metrics": {"nozzleB": nb, "top": top},
        "plane_files_sha256": plane_files,
        "not_established": "OpenFOAM acceptance of the plane (PENDING the user's CFD0 dry run); physical validity; "
                           "MOC error upstream of x_s (shared by the plane and the compared MOC value).",
    }
    inputs = {C.PKL["refined"]: pkl_sha, E07B_SCRIPT: None, E10_SCRIPT: None}
    out = write_result("r2_d6", __file__, t0, inputs, result,
                       extra_scripts=[E07B_SCRIPT, C.REPO / "tests/experiments/nozzle/moc_ext_e07_forward_replay.py"])
    print("R2-D6", out["status"], out["L_star"], round(out["wall_time_s"], 1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=4, metavar=("CASE", "N", "DTH", "OUT"))
    a = ap.parse_args()
    if a.child:
        child(a.child[0], int(a.child[1]), float(a.child[2]), a.child[3])
    else:
        main()
