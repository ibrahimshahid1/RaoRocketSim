"""R2-D5 (numerical verification): fixed-wall forward-net ladder on the accepted 48/64 Nozzle-B wall, RAW values.

Opt-in rev2 diagnostic (work package B3, stage 1). E07b exit-limited harness with the production KL start line; levels
(n_start, dtheta_kernel_deg) halve together. Each level runs in a child process with a hard timeout (1680 s minus the
elapsed ladder time); L4 runs only if t1 + t2 + t3 + t3 (t3/t2) <= 1500 s. Stage 2: GCI and order evidence of the
recorded raw values via B2's moc_ext_cfd_uncertainty (rev2.1 policy, imported, not modified).
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d5_fixed_wall_ladder [--gci-only]
"""

from __future__ import annotations

import argparse
import inspect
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

LEVELS = (("L1", 32, 0.125), ("L2", 64, 0.0625), ("L3", 128, 0.03125), ("L4", 256, 0.015625))
TOTAL_LIMIT_S = 1680.0
PROJECTION_LIMIT_S = 1500.0
WALL_X = (0.5, 1.0, 1.5, 2.0, 2.5)
EXIT_R_FRAC = (0.0, 0.5, 0.9)
MAX_RRCS = 5000
E07B_SCRIPT = C.REPO / "tests/experiments/nozzle/moc_ext_e07b_exit_limited_replay.py"
UNC_SCRIPT = C.REPO / "tests/experiments/nozzle/moc_ext_cfd_uncertainty.py"
H5B_TOL = 1e-3
STAGE1_PROVENANCE = ("id", "generated_by", "command", "git_head", "script_sha256", "lrekit_sources_sha256",
                     "input_sha256", "wall_time_s")


def project_l4(t1, t2, t3):
    """Projected ladder total if L4 costs t3 (t3/t2); L4 runs iff the projection is <= 1500 s."""
    proj = t1 + t2 + t3 + t3 * (t3 / t2)
    return {"t1_s": t1, "t2_s": t2, "t3_s": t3, "projected_total_s": proj, "limit_s": PROJECTION_LIMIT_S,
            "run_L4": bool(proj <= PROJECTION_LIMIT_S)}


def child_timeout(elapsed, total=TOTAL_LIMIT_S):
    return total - elapsed


def corrector_tolerances():
    from lrekit.components.nozzle.solvers import nasa
    out = {}
    for name in ("_calc_interior_mesh_point", "_calc_arc_wall_point_raw", "_calc_special_wall_point_at",
                 "_calc_arc_wall_point_with_special", "_calc_axial_mesh_point"):
        f = getattr(nasa, name, None)
        if f is None:
            continue
        sig = inspect.signature(f)
        out[name] = {"file_line": f"{C.rel(inspect.getsourcefile(f))}:{inspect.getsourcelines(f)[1]}",
                     **{k: sig.parameters[k].default for k in ("conv_tol", "max_iter") if k in sig.parameters}}
    return out


def level_values(rep, gamma=C.GAMMA):
    from tests.experiments.nozzle.moc_ext_r2_d2_exit_plane_mach import exit_plane_integrals
    ex = rep["exit_plane"]
    r, M, th = np.asarray(ex["r"]), np.asarray(ex["M"]), np.asarray(ex["theta"])
    integ = exit_plane_integrals(r, M, th, gamma)
    wx, wM = rep["wall"]["x"], rep["wall"]["M"]
    o = np.argsort(wx)
    r_E = float(r.max())
    return {"cf_vac": rep["cf"], "cf_vac_recomputed": integ["cf_vac"], "mdot_exit": rep["mdot_exit"],
            "mdot_exit_recomputed": integ["mdot"], "mdot_start": rep["mdot_start"],
            "mdot_exit_rel_to_start": rep["mdot_exit_rel_to_start"], "exit_mbar": integ["mbar"],
            "wall_M": {f"{x:g}": float(np.interp(x, wx[o], wM[o])) for x in WALL_X},
            "exit_M": {f"{f:g}": float(np.interp(f * r_E, r, M)) for f in EXIT_R_FRAC}, "r_E": r_E,
            "n_exit_samples": int(r.size)}


def child(label, n, dth, out_json):
    from lrekit.components.nozzle.solvers.nasa import ArcWall
    from tests.experiments.nozzle.moc_ext_e07_forward_replay import bell_nodes_from_solution
    from tests.experiments.nozzle.moc_ext_e07b_exit_limited_replay import replay_wall_limited
    t0 = time.time()
    sol = C.load_solution("refined")
    kernel = sol.construction_diagnostics["bde_artifacts"]["kernel"]
    theta_B, theta_E = float(kernel.theta_B), float(sol.theta_E)
    arc = ArcWall(1.0, 0.382, theta_B)
    xb, rb, _ = bell_nodes_from_solution(sol, arc)
    del sol
    rep = replay_wall_limited(theta_B, xb, rb, theta_E, n_kernel=n, dtheta_deg=dth, max_rrcs=MAX_RRCS)
    wx, wth = rep["wall"]["x"], rep["wall"]["theta"]
    kr = next((j for j, (x, t) in enumerate(zip(wx, wth)) if x >= arc.x_end - 1e-9 or t >= theta_B - 1e-6), None)
    res = {"label": label, "n_start": n, "dtheta_kernel_deg": dth, "complete": rep["complete"],
           "stop_reason": rep["stop_reason"], "n_rows": rep["n_rows"], "fold_location": rep["fold_location"],
           "limited_stats": rep["limited_stats"], "containment_violations": rep["containment_violations"],
           "max_abs_mdot_rel_err_checked_rows": rep["max_abs_mdot_rel_err_checked_rows"],
           "march_wall_time_s": rep["march_wall_time_s"], "theta_B_deg": math.degrees(theta_B),
           "capacity": {"max_rrcs": MAX_RRCS, "n_rows": rep["n_rows"], "rows_to_B": None if kr is None else kr + 2,
                        "margin_rows": MAX_RRCS - rep["n_rows"], "capacity_reached": rep["stop_reason"] == "max_rrcs"}}
    arrays = {"wall_x": rep["wall"]["x"], "wall_M": rep["wall"]["M"], "wall_theta": rep["wall"]["theta"]}
    if rep["complete"]:
        res["values"] = level_values(rep)
        res["dod_margins"] = rep["dod_margins"]
        arrays.update({"exit_r": rep["exit_plane"]["r"], "exit_M": rep["exit_plane"]["M"],
                       "exit_theta": rep["exit_plane"]["theta"]})
    np.savez_compressed(r2_dir("r2_d5") / f"level_{label}.npz", **arrays)
    res["child_wall_time_s"] = time.time() - t0
    with open(out_json, "w") as f:
        json.dump(C.jsonable(res), f, indent=1)


def run_level(label, n, dth, timeout):
    out = r2_dir("r2_d5") / f"_child_{label}.json"
    t0 = time.time()
    cmd = [sys.executable, "-m", "tests.experiments.nozzle.moc_ext_r2_d5_fixed_wall_ladder", "--child", label, str(n),
           str(dth), str(out)]
    base = {"label": label, "n_start": n, "dtheta_kernel_deg": dth, "hard_timeout_s": timeout}
    if timeout <= 0:
        return base | {"status": "FAIL-TIMEOUT", "reason": "no time left in the 1680 s budget", "wall_time_s": 0.0}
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
    res["status"] = "COMPLETE" if res["complete"] else "FAIL"
    if not res["complete"]:
        res["reason"] = f"stop_reason {res['stop_reason']}"
    return res


def raw_sequences(levels):
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    seq = {"labels": [v["label"] for v in done]}
    if not done:
        return seq
    keys = {"cf_vac": lambda v: v["values"]["cf_vac"], "mdot_exit": lambda v: v["values"]["mdot_exit"],
            "exit_mbar": lambda v: v["values"]["exit_mbar"]}
    keys.update({f"wall_M_x{x:g}": (lambda v, x=x: v["values"]["wall_M"][f"{x:g}"]) for x in WALL_X})
    keys.update({f"exit_M_rfrac{f:g}": (lambda v, f=f: v["values"]["exit_M"][f"{f:g}"]) for f in EXIT_R_FRAC})
    for k, fn in keys.items():
        vals = [fn(v) for v in done]
        diffs = list(np.diff(vals))
        seq[k] = {"values": vals, "successive_differences": diffs,
                  "raw_monotone": bool(len(diffs) >= 2 and (all(d > 0 for d in diffs) or all(d < 0 for d in diffs))),
                  "ratios_of_successive_differences": [diffs[i + 1] / diffs[i] if diffs[i] != 0 else None
                                                       for i in range(len(diffs) - 1)]}
    return seq


def iteration_tolerance(tols):
    """Largest unit-process corrector tolerance (relative, nasa.py _safe_rel_err) of the harness."""
    return max(float(v["conv_tol"]) for v in tols.values() if "conv_tol" in v)


def gci_series(levels, gamma=C.GAMMA):
    """Observable sequences (coarse to fine) of the completed levels, with the policy observable of each."""
    from tests.experiments.nozzle.moc_ext_r2_d4_thrust_mass_pair import mdot_1d_ideal
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    m1d = mdot_1d_ideal(gamma)
    out = {"cf_vac": ("cf_vac", [v["values"]["cf_vac"] for v in done]),
           "mdot_exit_over_mdot_1d": ("mdot", [v["values"]["mdot_exit"] / m1d for v in done]),
           "exit_mbar": ("exit_mbar", [v["values"]["exit_mbar"] for v in done])}
    out.update({f"wall_M_x{x:g}": ("mach_sample", [v["values"]["wall_M"][f"{x:g}"] for v in done]) for x in WALL_X})
    out.update({f"exit_M_rfrac{f:g}": ("mach_sample", [v["values"]["exit_M"][f"{f:g}"] for v in done])
                for f in EXIT_R_FRAC})
    return [v["label"] for v in done], [v["dtheta_kernel_deg"] for v in done], out


def ladder_gci(f_coarse_to_fine, h_coarse_to_fine, observable, rel_tol):
    """B2 order_evidence on fine-to-coarse levels; iteration error = corrector tolerance x max|f| (absolute)."""
    from tests.experiments.nozzle import moc_ext_cfd_uncertainty as U
    f, h = list(reversed(f_coarse_to_fine)), list(reversed(h_coarse_to_fine))
    if len(f) < 3:
        return {"status": "UNAVAILABLE", "reason": f"{len(f)} completed levels (< 3)"}
    it = rel_tol * max(abs(v) for v in f)
    ev = U.order_evidence(f, h, observable=observable, source="moc", iteration_error=it)
    g = ev["gci"]
    return {"status": g["status"], "reason": g["reason"], "observable": observable, "iteration_error_abs": it,
            "f_fine_to_coarse": f, "h_fine_to_coarse": h, "p_fine_triplet": g.get("p"),
            "p_celik_abs_fine_triplet": (g.get("p_celik_abs") or {}).get("p"),
            "U_abs": g["absolute"]["U"], "U_rel": (g.get("relative") or {}).get("U_rel"),
            "relative_status": (g.get("relative") or {}).get("status"), "phi_ext21": g.get("phi_ext21"),
            "triplet_status": [t["status"] for t in ev["triplets"]], "p_triplets": ev["p_triplets"],
            "order_stable": ev["order_stable"], "spread_p": ev["spread_p"], "agree_eligible": ev["agree_eligible"],
            "order_rule": ev["rule"], "order_reason": ev["reason"], "order_evidence": ev}


def h5_decisions(cf_gci, raw_monotone, tol=H5B_TOL):
    avail = cf_gci.get("status") == "AVAILABLE"
    h5a = "PASS" if (avail and raw_monotone) else "FAIL"
    if not avail:
        h5b = "NOT_TESTABLE (fine-triplet GCI %s)" % cf_gci.get("status")
    else:
        h5b = "PASS" if cf_gci["U_rel"] is not None and cf_gci["U_rel"] <= tol else "FAIL"
    return h5a, h5b


def gci_step(levels, tols, gamma=C.GAMMA):
    from tests.experiments.nozzle import moc_ext_cfd_uncertainty as U
    labels, h, series = gci_series(levels, gamma)
    tol = iteration_tolerance(tols)
    per = {k: ladder_gci(f, h, obs, tol) for k, (obs, f) in series.items()}
    return {"policy_version": U.POLICY_VERSION, "policy_sha256": U.POLICY_SHA256, "module_sha256": C.sha256(UNC_SCRIPT),
            "levels_fine_to_coarse": list(reversed(labels)),
            "h_definition": "h = dtheta_kernel_deg (n_start = 4/dtheta, so r21 = r32 = 2 exactly)",
            "iteration_error_source": f"max harness corrector conv_tol {tol:g} (relative) x max|f| per observable",
            "source": "moc (floor 1e-10 x max(|f1|, floor_scale))",
            "normalisation": {"cf_vac": "p0 pi Rt^2 (A* = pi Rt^2)", "mdot_exit_over_mdot_1d": "mdot_1d_ideal(gamma) "
                              "of moc_ext_r2_d4_thrust_mass_pair (pi rho* a* Rt^2, rho0 sqrt(R T0) units)"},
            "observables": per}


def _alarm(*_):
    raise TimeoutError("R2-D5 backstop alarm")


def main():
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(TOTAL_LIMIT_S) + 90)
    report = C.load_report()
    pkl_sha = report["artifact_sha256"]["refined_solution.pkl"]
    levels, proj = [], None
    for label, n, dth in LEVELS:
        if label == "L4":
            t = {v["label"]: v["wall_time_s"] for v in levels if v.get("status") == "COMPLETE"}
            if all(k in t for k in ("L1", "L2", "L3")):
                proj = project_l4(t["L1"], t["L2"], t["L3"])
            if proj is None or not proj["run_L4"]:
                levels.append({"label": label, "n_start": n, "dtheta_kernel_deg": dth, "status": "NOT_RUN",
                               "reason": "projection rule not met" if proj else "projection unavailable "
                                                                                  "(an earlier level did not complete)"})
                break
        timeout = child_timeout(time.time() - t0)
        v = run_level(label, n, dth, timeout)
        levels.append(v)
        print(label, v["status"], v.get("stop_reason"), v.get("n_rows"), round(v["wall_time_s"], 1),
              v.get("values", {}).get("cf_vac"), flush=True)
    total = time.time() - t0
    signal.alarm(0)
    seq = raw_sequences(levels)
    figs = make_figure(levels) if any(v.get("status") == "COMPLETE" for v in levels[:3]) else []
    run_levels = [v for v in levels if v["status"] != "NOT_RUN"]
    all_complete = all(v["status"] == "COMPLETE" for v in run_levels)
    result = {
        "status": "RAW-COMPLETE" if all_complete and total <= 1800 else "RAW-PARTIAL",
        "stage": "1 of 2 (raw ladder values; GCI and admissibility in stage 2 via B2 moc_ext_cfd_uncertainty)",
        "evidence_class": "numerical verification (code-to-code); not benchmark agreement or validation",
        "labels": ["DIAGNOSTIC", "fixed wall (accepted 48/64 Nozzle-B wall), production KL start line (V0)"],
        "hypotheses": {
            "D5-levels": {"criterion": "each level completes, else FAIL with its stop reason; a level killed by the "
                                       "hard timeout is FAIL-TIMEOUT; total runtime <= 30 min",
                          "result": {v["label"]: v["status"] for v in levels}, "total_runtime_s": total},
            "H5a": {"statement": "C_F,vac converges monotonically with an AVAILABLE GCI under the rev2 policy",
                    "result": "PENDING (stage 2: GCI needs B2's accepted module)",
                    "raw_monotone_cf": seq.get("cf_vac", {}).get("raw_monotone")},
            "H5b": {"statement": "GCI_CF at the finest level <= 1e-3 relative",
                    "result": "PENDING (stage 2: GCI needs B2's accepted module)"},
        },
        "gci": {"status": "UNAVAILABLE", "reason": "stage 1: B2's moc_ext_cfd_uncertainty not yet accepted; raw values "
                                                   "recorded first per the spec"},
        "configuration": {
            "harness": "moc_ext_e07b_exit_limited_replay.replay_wall_limited (march_limited; x_exit 2.94, mass_tol "
                       f"0.02, on_invalid 'stop', max_rrcs {MAX_RRCS})",
            "wall": "arc(Rt 1, Rd 0.382, theta_B) + SplineWall through the refined (48/64) BVP wall nodes",
            "start_line": "production _make_throat_initial_line('kliegel_levine', Ru/Rt 1.5, n_start points)",
            "levels": [list(x) for x in LEVELS], "total_limit_s": TOTAL_LIMIT_S,
            "projection_rule": "L4 iff t1 + t2 + t3 + t3 (t3/t2) <= 1500 s (child wall times incl. process start)",
            "observables": {"cf_vac": "exit-plane C_F,vac (p0 pi Rt^2)", "mdot_exit": "exit-plane mass flow",
                            "exit_mbar": "rho u_x-weighted exit-plane Mach", "wall_M": f"wall Mach at x/Rt {WALL_X}",
                            "exit_M": f"exit Mach at r/r_E {EXIT_R_FRAC}"},
            "iteration_error_source": corrector_tolerances(),
        },
        "projection": proj,
        "metrics": {"levels": levels, "raw_sequences": seq},
        "figures": figs,
        "not_established": "GCI, observed order and admissibility (stage 2); independence from the shared KL start "
                           "line (n_start varies with dtheta, so start-line and kernel error are inside the ladder); "
                           "physical validity.",
    }
    apply_gci(result)
    out = write_result("r2_d5", __file__, t0, {C.PKL["refined"]: pkl_sha, E07B_SCRIPT: None}, result,
                       extra_scripts=EXTRA_SCRIPTS)
    print("R2-D5", out["status"], round(total, 1), proj)
    return out


EXTRA_SCRIPTS = [E07B_SCRIPT, C.REPO / "tests/experiments/nozzle/moc_ext_e07_forward_replay.py",
                 C.REPO / "tests/experiments/nozzle/moc_ext_r2_d2_exit_plane_mach.py",
                 C.REPO / "tests/experiments/nozzle/moc_ext_r2_d4_thrust_mass_pair.py", UNC_SCRIPT]


def apply_gci(result):
    levels = result["metrics"]["levels"]
    gci = gci_step(levels, result["configuration"]["iteration_error_source"])
    cf = gci["observables"]["cf_vac"]
    mono = result["metrics"]["raw_sequences"].get("cf_vac", {}).get("raw_monotone")
    h5a, h5b = h5_decisions(cf, bool(mono))
    hyp = result["hypotheses"]
    hyp["H5a"].update({"result": h5a, "raw_monotone_cf": mono, "gci_status_fine_triplet": cf.get("status"),
                       "p_triplets": cf.get("p_triplets"), "triplet_status": cf.get("triplet_status"),
                       "order_evidence_agree_eligible": cf.get("agree_eligible"), "spread_p": cf.get("spread_p")})
    hyp["H5b"].update({"result": h5b, "tol_rel": H5B_TOL, "U_rel_fine": cf.get("U_rel"), "U_abs_fine": cf.get("U_abs"),
                       "p_fine_triplet": cf.get("p_fine_triplet")})
    lv = hyp["D5-levels"]
    run = [v for v in levels if v["status"] != "NOT_RUN"]
    ok = all(v["status"] == "COMPLETE" for v in run) and lv["total_runtime_s"] <= 1800.0
    result["status"] = "PASS" if ok else "FAIL"
    result["status_rule"] = "PASS iff every run level completes and the ladder total is <= 30 min; H5a, H5b reported"
    result["stage"] = ("2 of 2 (stage-1 raw ladder values; stage-2 GCI and order evidence via B2 "
                       "moc_ext_cfd_uncertainty, rev2.1 policy)")
    result["gci"] = gci
    result["not_established"] = ("independence from the shared KL start line (n_start varies with dtheta, so start-line "
                                 "and kernel error are inside the ladder; not commensurate with a CFD1a comparison, "
                                 "policy cfd1a_matching); iteration error beyond the corrector tolerance (the interior "
                                 "unit process accepts a non-converged state with |dM/M| <= 5e-4 after max_iter, "
                                 "src/lrekit/components/nozzle/solvers/nasa.py:1434, not instrumented); physical "
                                 "validity.")
    return result


def gci_only():
    """Stage 2: GCI of the recorded stage-1 raw ladder (r2_d5/result.json); the ladder is not rerun."""
    t0 = time.time()
    path = r2_dir("r2_d5") / "result.json"
    sha_in = C.sha256(path)
    result = json.load(open(path))
    prov = result.pop("stage_1_provenance", None) or {k: result.get(k) for k in STAGE1_PROVENANCE} | {
        "result_json_sha256": sha_in}
    for k in STAGE1_PROVENANCE:
        result.pop(k, None)
    result["stage_1_provenance"] = prov
    apply_gci(result)
    out = write_result("r2_d5", __file__, t0, {path: sha_in, C.PKL["refined"]: prov["input_sha256"][C.rel(C.PKL[
        "refined"])]}, result, extra_scripts=EXTRA_SCRIPTS)
    cf = out["gci"]["observables"]["cf_vac"]
    print("R2-D5", out["status"], "H5a", out["hypotheses"]["H5a"]["result"], "H5b", out["hypotheses"]["H5b"]["result"],
          cf["status"], cf["p_triplets"], cf["U_rel"])
    return out


def make_figure(levels):
    plt = C.setup_style()
    from matplotlib.gridspec import GridSpec
    done = [v for v in levels if v.get("status") == "COMPLETE"]
    d = r2_dir("r2_d5")
    data = {v["label"]: dict(np.load(d / f"level_{v['label']}.npz")) for v in done}
    col = {"L1": C.COLORS["muted"], "L2": C.COLORS["teal"], "L3": C.COLORS["accent"], "L4": C.COLORS["ink"]}
    fig = plt.figure(figsize=(C.FULL_W, 5.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.42, left=0.13, right=0.98, top=0.95, bottom=0.09)
    h = [v["dtheta_kernel_deg"] for v in done]
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(h, [v["values"]["cf_vac"] for v in done], marker="o", ms=3, color=C.COLORS["ink"])
    ax.set_xscale("log", base=2)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.set_xlabel("Δθ$_{kernel}$ (deg), n$_{start}$ = 4/Δθ (–)")
    ax.set_ylabel("exit-plane C$_{F,vac}$ (–)")
    C.panel_label(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    fin_v = done[-1]["values"]
    for key, lab, c_ in (("cf_vac", "C$_{F,vac}$", C.COLORS["ink"]), ("mdot_exit", "ṁ$_{exit}$", C.COLORS["teal"]),
                         ("exit_mbar", "exit mass-avg. M", C.COLORS["accent"])):
        ax.plot(h[:-1], [abs(v["values"][key] / fin_v[key] - 1.0) for v in done[:-1]], marker="o", ms=3, color=c_,
                label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Δθ$_{kernel}$ (deg)")
    ax.set_ylabel(f"|f / f$_{{{done[-1]['label']}}}$ − 1| (–)")
    ax.legend(loc="lower right", fontsize=6.3)
    C.panel_label(ax, "b")
    ax = fig.add_subplot(gs[1, 0])
    fin = done[-1]["label"]
    xf, Mf = data[fin]["wall_x"], data[fin]["wall_M"]
    for v in done[:-1]:
        a = data[v["label"]]
        m = (xf >= a["wall_x"].min()) & (xf <= a["wall_x"].max())
        ax.plot(xf[m], np.interp(xf[m], a["wall_x"], a["wall_M"]) - Mf[m], color=col[v["label"]], lw=0.9,
                label=f"{v['label']} − {fin}")
    ax.axhline(0, color=C.COLORS["muted"], lw=0.5)
    ax.set_xlabel("x / R$_t$ (–)")
    ax.set_ylabel("wall ΔM (–)")
    ax.legend(loc="best", fontsize=6.3)
    C.panel_label(ax, "c")
    ax = fig.add_subplot(gs[1, 1])
    for v in done:
        a = data[v["label"]]
        ax.plot(a["exit_r"], a["exit_M"], color=col[v["label"]], lw=0.9, label=v["label"])
    ax.set_xlabel("r / R$_t$ at x = 2.94 R$_t$ (–)")
    ax.set_ylabel("exit-plane Mach number (–)")
    ax.legend(loc="best", fontsize=6.3)
    C.panel_label(ax, "d")
    for a in fig.axes:
        a.grid(True)
    return [C.save_figure(fig, d, "r2_fixed_wall_ladder")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=4, metavar=("LABEL", "N", "DTH", "OUT"))
    ap.add_argument("--gci-only", action="store_true")
    a = ap.parse_args()
    if a.child:
        child(a.child[0], int(a.child[1]), float(a.child[2]), a.child[3])
    elif a.gci_only:
        gci_only()
    else:
        main()
