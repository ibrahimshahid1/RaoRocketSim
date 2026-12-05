"""T2 follow-up: what the two new opt-in options do against the same NASA/JPL data.

Options (src, IBR-32):
  CoolingSpec.bartz_derate = "bmg1965_air"            -> correlations.bartz_derate_factor
  CoolingSpec.coolant_heat_transfer_model = "gas_*"   -> screens.gas_coolant_coefficient

Both were fitted on, or taken from, these same data sets, so agreement here is a
wiring and calibration check, NOT independent validation:
  * the derate is 1/(1 + section bias) of BMG runs 269/275/278; runs 262/298/311 come
    from the same rig and nozzle, at other pressures and temperatures;
  * gas_meyer1995 is the author's own regression of the TS1 tube data.

Reads the per-station records written by t2_gas_bartz_compare.py and
t2_cool_compare.py (run those first) and writes

  builds/nasa_hotfire_validation_2026-12-05/t2_options_check.{json,md}

Run from the repository root:

    .venv-jax/bin/python tests/experiments/validation/nasa_hotfire/t2_options_check.py
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
from CoolProp.CoolProp import PropsSI

REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from lrekit.components.cooling.correlations import (  # noqa: E402
    BMG1965_AIR_DERATE,
    bartz_derate_factor,
)
from lrekit.components.cooling.screens import gas_coolant_coefficient  # noqa: E402

OUTDIR = REPO / "builds" / "nasa_hotfire_validation_2026-12-05"
DATA = pathlib.Path(__file__).resolve().parent / "data" / "meyer_tm106985.json"
FIT_RUNS = ("269", "275", "278")
THROAT_Z_OVER_L = 0.603


def stats(r):
    r = np.asarray(r, dtype=float)
    return {"n": int(r.size), "bias_pct": float(100 * (r.mean() - 1)),
            "rms_pct": float(100 * np.sqrt(np.mean((r - 1) ** 2))),
            "min": float(r.min()), "max": float(r.max())}


def gas_side():
    R = json.loads((OUTDIR / "t2_gas_results.json").read_text())
    out = {"preset": BMG1965_AIR_DERATE, "runs": {}, "pooled": {}}
    pool = {}
    for tid, run in R["runs"].items():
        st = run["stations"]
        ar = np.array([s["A_over_Astar"] for s in st])
        sup = np.array([s["z_over_L"] > THROAT_Z_OVER_L for s in st])
        f, _ = bartz_derate_factor("bmg1965_air", ar, sup)
        rows = []
        for s, fi in zip(st, f):
            rows.append({"z_over_L": s["z_over_L"], "section": s["section"], "A_over_Astar": s["A_over_Astar"],
                         "ratio_bartz": s["ratio"], "factor": float(fi), "ratio_derated": float(s["ratio"] * fi)})
        by = {}
        for sec in ("convergent", "throat_region", "divergent"):
            sel = [r for r in rows if r["section"] == sec]
            by[sec] = {"bartz": stats([r["ratio_bartz"] for r in sel]),
                       "derated": stats([r["ratio_derated"] for r in sel])}
            key = ("fit_runs_269_275_278" if tid in FIT_RUNS else "other_runs_262_298_311", sec)
            pool.setdefault(key, {"bartz": [], "derated": []})
            pool[key]["bartz"] += [r["ratio_bartz"] for r in sel]
            pool[key]["derated"] += [r["ratio_derated"] for r in sel]
        by["all"] = {"bartz": stats([r["ratio_bartz"] for r in rows]),
                     "derated": stats([r["ratio_derated"] for r in rows])}
        out["runs"][tid] = {"pt_psia": run["pt_psia"], "Tt0_R": run["Tt0_R"], "in_fit": tid in FIT_RUNS,
                            "sections": by, "stations": rows}
    for (grp, sec), v in pool.items():
        out["pooled"].setdefault(grp, {})[sec] = {k: stats(x) for k, x in v.items()}
    return out


def n2(T, P):
    return {k: PropsSI(c, "T", T, "P", P, "Nitrogen") for k, c in (("mu", "V"), ("cp", "C"), ("k", "L"))}


def nu_src(model, G, D, Tb, Tw, P, x_over_D=None):
    b = n2(Tb, P)
    h = float(gas_coolant_coefficient(G, D, {"k": b["k"], "cp": b["cp"]}, mu_bulk=b["mu"],
                                      T_bulk=Tb, T_wall=Tw, model=model, x_over_D=x_over_D))
    return h * D / b["k"]


def coolant_side():
    R = json.loads((OUTDIR / "t2_cool_results.json").read_text())
    geo = json.loads(DATA.read_text())["geometry"]
    D1 = geo["TS1"]["inside_diameter"]["si"]
    out = {"TS1_RDG169": [], "TS5_RDG285": [], "identity_max_rel_diff_vs_author_fit": 0.0}
    worst = 0.0
    for case in R["route_A_TS1_RDG169"]["cases"]:
        P = case["P_MPa"] * 1e6
        rows = []
        for s in case["stations"]:
            if s["region"] != "central":
                continue
            nu_m = nu_src("gas_meyer1995", case["G_kg_m2s"], D1, s["Tb_K"], s["Tw_inside_K"], P)
            nu_t = nu_src("gas_taylor", case["G_kg_m2s"], D1, s["Tb_K"], s["Tw_inside_K"], P,
                          x_over_D=s["x_cm"] / 100 / D1)
            worst = max(worst, abs(nu_m / s["Nu_modTaylor"] - 1))
            rows.append({"x_cm": s["x_cm"], "ST": s["Nu_ST"] / s["Nu_exp"],
                         "gas_meyer1995": nu_m / s["Nu_exp"], "gas_taylor": nu_t / s["Nu_exp"]})
        out["TS1_RDG169"].append({"P_MPa": case["P_MPa"], "k_wall_factor": case["k_wall_factor"],
                                  **{m: stats([r[m] for r in rows]) for m in ("ST", "gas_meyer1995", "gas_taylor")}})
    Dh = R["route_C_TS5_RDG285"]["Dh_m"]
    for case in R["route_C_TS5_RDG285"]["cases"]:
        P = case["P_MPa"] * 1e6
        grp = {}
        for r in case["rows"]:
            if r["region"] not in ("pre_bend_straight", "in_bend"):
                continue
            nu_m = nu_src("gas_meyer1995", case["G_kg_m2s"], Dh, r["Tb_K"], r["Tw_inside_K"], P)
            worst = max(worst, abs(nu_m / r["Nu_modTaylor"] - 1))
            C = r["C_lrekit_curv"] if r["region"] == "in_bend" else 1.0
            g = grp.setdefault(f"{r['wall']}_{r['region']}", {"ST": [], "gas_meyer1995": [], "gas_meyer1995_x_C": []})
            g["ST"].append(r["Nu_ST"] / r["Nu_exp_reconstructed"])
            g["gas_meyer1995"].append(nu_m / r["Nu_exp_reconstructed"])
            g["gas_meyer1995_x_C"].append(nu_m * C / r["Nu_exp_reconstructed"])
        out["TS5_RDG285"].append({"P_MPa": case["P_MPa"], "wall_dT_factor": case["wall_dT_factor"],
                                  "groups": {k: {m: stats(v) for m, v in g.items()} for k, g in grp.items()}})
    out["identity_max_rel_diff_vs_author_fit"] = worst
    return out


def nominal(cases, **match):
    return next(c for c in cases if all(c[k] == v for k, v in match.items()))


def main():
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                         text=True).stdout.strip()
    G, C = gas_side(), coolant_side()
    res = {"git_head": rev, "note": "in-sample calibration and wiring check, not independent validation",
           "gas_side": G, "coolant_side": C}
    (OUTDIR / "t2_options_check.json").write_text(json.dumps(res, indent=1, default=float) + "\n")

    L = ["# T2 follow-up: the new opt-in options against the same data", "",
         "Generated by `tests/experiments/validation/nasa_hotfire/t2_options_check.py` at git "
         f"{rev} (working tree). Ratios are pred/meas. **Both options were fitted on, or taken from, these "
         "data sets, so this is a wiring and calibration check, not independent validation.**", "",
         "## Gas side: `bartz_derate=\"bmg1965_air\"` vs Back-Massier-Gier", "",
         f"Preset multipliers: {G['preset']}. Cells: bias / RMS of h_pred/h_meas.", "",
         "| Runs | Section | plain Bartz | derated |", "|---|---|---|---|"]
    for grp in ("fit_runs_269_275_278", "other_runs_262_298_311"):
        for sec in ("convergent", "throat_region", "divergent"):
            v = G["pooled"][grp][sec]
            L.append(f"| {grp} | {sec} | {v['bartz']['bias_pct']:+.0f}% / {v['bartz']['rms_pct']:.0f}% "
                     f"| {v['derated']['bias_pct']:+.0f}% / {v['derated']['rms_pct']:.0f}% |")
    L += ["", "| Run | p_t psia | T_t0 R | all stations, plain | all stations, derated |", "|---|---|---|---|---|"]
    for tid, r in G["runs"].items():
        a = r["sections"]["all"]
        L.append(f"| {tid}{' (fit)' if r['in_fit'] else ''} | {r['pt_psia']} | {r['Tt0_R']} | "
                 f"{a['bartz']['bias_pct']:+.0f}% / {a['bartz']['rms_pct']:.0f}% | "
                 f"{a['derated']['bias_pct']:+.0f}% / {a['derated']['rms_pct']:.0f}% |")
    L += ["", "## Coolant side: `coolant_heat_transfer_model` vs Meyer GN2", "",
          f"`gas_coolant_coefficient(model='gas_meyer1995')` reproduces the author's fit to "
          f"{C['identity_max_rel_diff_vs_author_fit']:.1e} relative (identity check).", "",
          "TS1 circular, RDG 169, central stations (mean pred/meas, min-max):", "",
          "| P MPa | k_wall factor | Sieder-Tate | gas_meyer1995 | gas_taylor |", "|---|---|---|---|---|"]
    for c in C["TS1_RDG169"]:
        L.append(f"| {c['P_MPa']} | {c['k_wall_factor']} | " + " | ".join(
            f"{c[m]['bias_pct'] / 100 + 1:.3f} ({c[m]['min']:.3f}-{c[m]['max']:.3f})"
            for m in ("ST", "gas_meyer1995", "gas_taylor")) + " |")
    L += ["", "TS5 AR-10, RDG 285, nominal wall correction (mean pred/meas; in-bend rows also with LREKit's "
          "opt-in curvature factor C; every pressure and wall-correction case is in the JSON):", "",
          "| P MPa | group | Sieder-Tate | gas_meyer1995 | gas_meyer1995 x C |", "|---|---|---|---|---|"]
    for c in C["TS5_RDG285"]:
        if c["wall_dT_factor"] != 1.0:
            continue
        for k, g in sorted(c["groups"].items()):
            L.append(f"| {c['P_MPa']} | {k} | " + " | ".join(
                f"{g[m]['bias_pct'] / 100 + 1:.3f}" for m in ("ST", "gas_meyer1995", "gas_meyer1995_x_C")) + " |")
    (OUTDIR / "t2_options_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
