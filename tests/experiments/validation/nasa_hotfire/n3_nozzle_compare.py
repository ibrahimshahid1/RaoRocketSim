"""N3: NASA hot-fire nozzle performance (TP-2725, TP-3576) vs LREKit's unchanged nozzle models.

Assessment only: nothing is fitted or tuned. Reads the reviewed transcriptions in
``data/tp2725.json`` and ``data/tp3576.json`` and writes

    builds/nasa_hotfire_validation_2026-12-05/n3_results.json
    builds/nasa_hotfire_validation_2026-12-05/n3_results.md
    builds/nasa_hotfire_validation_2026-12-05/n3_wall_pressure.png

Run (light, single process, about 10 s):

    .venv-jax/bin/python tests/experiments/validation/nasa_hotfire/n3_nozzle_compare.py

Predictors (all evaluated at the reported effective chamber pressure P_c,e,
mixture ratio O/F and nominal exit area ratio, vacuum):

* CEA_eq / CEA_fr: RocketCEA (NASA CEA) 1-D equilibrium and frozen-at-chamber
  vacuum Isp and C_F = Isp_vac * g / c*.  Propellant cards: TP-2725 'GOX' + 'GH2'
  (both gaseous at 298.15 K; measured injection 275-296 K);
  TP-3576 'LOX' (liquid at 90.17 K; measured 107-122 K at 13-19 MPa) + 'GH2'
  (298.15 K; measured 296-301 K).  Inlet-enthalpy bias is quantified by comparing
  CEA_eq with the report's own ODE reference (C_F/eta_CF, Isp/eta_Isp, c*/eta_c*).
* LREKit 1-D: ``lrekit.core.gas_dynamics.thrust_coefficient`` with constant gamma
  (vacuum, Pa=0), c* from ``characteristic_velocity(gamma, Ru/MW_ch, Tc_CEA)``,
  Isp = C_F c*/g0.  Gamma declared before comparison:
    - PRIMARY  gamma_ch_eq : CEA equilibrium chamber gamma per case;
    - gamma_fr_thr         : CEA frozen (frozen at chamber) throat gamma per case;
    - gamma_lib = 1.26     : LREKit's built-in LOX/LH2 record
                             (src/lrekit/thermochemistry/propellants.py, 'LOX/LH2').
* Divergence: ``lrekit.components.nozzle.comparison.divergence_loss_2d`` on the
  report contour (truncated by interpolation for the short nozzles), and
  ``lrekit.components.nozzle.conical.conical_divergence_factor`` at the lip angle of
  the last contour segment.  Applied multiplicatively to C_F (and Isp).
* Boundary-layer (viscous drag) and finite-rate kinetic losses are NOT modelled by
  LREKit's simple path; no correction is invented.  Combustion (c*) loss is not
  predicted either: predicted c* efficiency is 100 % by construction.

Signed deltas are (pred - meas)/meas in percent.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "builds/nasa_hotfire_validation_2026-12-05"

import numpy as np  # noqa: E402

from lrekit.core.gas_dynamics import (  # noqa: E402
    characteristic_velocity,
    isentropic_pressure_ratio,
    mach_from_area_ratio,
    thrust_coefficient,
)
from lrekit.components.nozzle.comparison import divergence_loss_2d  # noqa: E402
from lrekit.components.nozzle.conical import conical_divergence_factor  # noqa: E402
from lrekit.thermochemistry.propellants import get_propellant  # noqa: E402

os.environ.setdefault("MPLBACKEND", "Agg")
from rocketcea.cea_obj import CEA_Obj  # noqa: E402

PSI = 6894.757293168
G0 = 9.80665
GC_FT = 32.174
RU = 8.31446261815324
GAMMA_LIB = float(get_propellant("LOX/LH2").gamma)

CEA = {
    "tp2725": CEA_Obj(oxName="GOX", fuelName="GH2"),
    "tp3576": CEA_Obj(oxName="LOX", fuelName="GH2"),
}
PROP_CARDS = {
    "tp2725": "RocketCEA oxName='GOX', fuelName='GH2' (gaseous, 298.15 K reference enthalpies)",
    "tp3576": "RocketCEA oxName='LOX' (liquid at 90.17 K), fuelName='GH2' (298.15 K)",
}


def pct(pred, meas):
    if pred is None:
        return None
    return 100.0 * (pred - meas) / meas


def fmt(x, spec="+.2f"):
    return "n/a" if x is None else format(x, spec)


# ----------------------------------------------------------------- models
def cea_point(src, pc_pa, mr, eps):
    c = CEA[src]
    pc = pc_pa / PSI
    iv_eq, cs_eq, tc_r = c.get_IvacCstrTc(Pc=pc, MR=mr, eps=eps, frozen=0)
    iv_fr, cs_fr, _ = c.get_IvacCstrTc(Pc=pc, MR=mr, eps=eps, frozen=1, frozenAtThroat=0)
    mw_ch, g_ch = c.get_Chamber_MolWt_gamma(Pc=pc, MR=mr, eps=eps)
    _, g_thr_fr = c.get_Throat_MolWt_gamma(Pc=pc, MR=mr, eps=eps, frozen=1)
    _, g_ex_fr = c.get_exit_MolWt_gamma(Pc=pc, MR=mr, eps=eps, frozen=1)
    return {
        "Pc_psia": pc, "Tc_K": tc_r / 1.8, "MW_ch": float(mw_ch),
        "gamma_ch_eq": float(g_ch), "gamma_thr_fr": float(g_thr_fr), "gamma_exit_fr": float(g_ex_fr),
        "eq": {"Isp_vac_s": float(iv_eq), "cstar_m_s": float(cs_eq) * 0.3048, "CF_vac": float(iv_eq) * GC_FT / float(cs_eq)},
        # CEA returns Isp=0 when the frozen expansion leaves its thermo-data range
        # (reading 124, O/F 2.78: frozen exit T about 158 K).  Report as null.
        "fr": ({"Isp_vac_s": float(iv_fr), "cstar_m_s": float(cs_fr) * 0.3048, "CF_vac": float(iv_fr) * GC_FT / float(cs_fr)}
               if float(iv_fr) > 0.0 else None),
    }


def cea_pw_over_pc(src, pc_pa, mr, eps, frozen):
    return 1.0 / float(CEA[src].get_PcOvPe(Pc=pc_pa / PSI, MR=mr, eps=eps, frozen=frozen, frozenAtThroat=0))


def lrekit_1d(gamma, eps, mw_kg_mol, tc):
    me = mach_from_area_ratio(eps, gamma, supersonic=True)
    pe = isentropic_pressure_ratio(me, gamma)
    cf = thrust_coefficient(me, gamma, pe, 0.0, eps)
    cstar = characteristic_velocity(gamma, RU / mw_kg_mol, tc)
    return {"gamma": gamma, "Me": me, "pe_over_pc": pe, "CF_vac": cf, "cstar_m_s": cstar, "Isp_vac_s": cf * cstar / G0}


def lrekit_pw(gamma, eps):
    return isentropic_pressure_ratio(mach_from_area_ratio(eps, gamma, supersonic=True), gamma)


def truncated_contour(points, rt_m, eps):
    """Report contour (m), truncated where r = rt*sqrt(eps) by linear interpolation."""
    x = np.array([p["x_m"] for p in points]); r = np.array([p["r_m"] for p in points])
    re = rt_m * math.sqrt(eps)
    if re >= r[-1] - 1e-9:
        xs, rs = x, r
        re = float(r[-1])
    else:
        k = int(np.searchsorted(r, re))  # r is monotonic increasing
        xe = x[k - 1] + (re - r[k - 1]) * (x[k] - x[k - 1]) / (r[k] - r[k - 1])
        xs = np.append(x[:k], xe); rs = np.append(r[:k], re)
    lip = math.atan2(rs[-1] - rs[-2], xs[-1] - xs[-2])
    return {"Rt": rt_m, "Re": float(re), "x": xs.tolist(), "y": rs.tolist(), "lip_angle_rad": lip,
            "Ln": float(xs[-1]), "n_points": int(len(xs))}


# ----------------------------------------------------------------- data
def load(name):
    return json.loads((HERE / "data" / f"{name}.json").read_text())


def case_inputs(src, doc, c):
    pce = c["chamber_pressure_effective"]["si"]
    mr = c["mixture_ratio"]["value"]
    eps = c["area_ratio"]["value"]
    if src == "tp3576":
        at = c["throat_area"]["si"]; rt = math.sqrt(at / math.pi)
    else:
        rt = doc["geometry"]["throat_radius"]["si"]
    return pce, mr, eps, rt


def run():
    t0 = time.time()
    docs = {"tp2725": load("tp2725"), "tp3576": load("tp3576")}
    results = {"meta": {
        "script": "tests/experiments/validation/nasa_hotfire/n3_nozzle_compare.py",
        "command": ".venv-jax/bin/python tests/experiments/validation/nasa_hotfire/n3_nozzle_compare.py",
        "sources": {k: {"id": d["source"]["id"], "sha256": d["source"]["sha256"], "review_state": d["review"]["review_state"]} for k, d in docs.items()},
        "rocketcea_version": __import__("rocketcea").__version__,
        "propellant_cards": PROP_CARDS,
        "gamma_choices": {"primary": "gamma_ch_eq (CEA equilibrium chamber gamma)", "alternates": ["gamma_thr_fr", f"gamma_lib={GAMMA_LIB}"]},
        "delta_convention": "(pred - meas)/meas * 100, signed",
        "not_modelled": ["boundary-layer skin friction / displacement (viscous drag)", "finite-rate kinetics", "combustion (c*) inefficiency", "throat discharge coefficient / 2-D transonic sonic-line effects"],
        "tuned_parameters": "none",
    }, "cases": [], "wall_pressure": {}, "extension_gain": {}}

    contour_cache = {}
    for src, doc in docs.items():
        pts = doc["geometry"]["contour"]["points"]
        for c in doc["cases"]:
            pce, mr, eps, rt = case_inputs(src, doc, c)
            cea = cea_point(src, pce, mr, eps)
            tc = cea["Tc_K"]; mw = cea["MW_ch"] / 1000.0
            gam = {"gamma_ch_eq": cea["gamma_ch_eq"], "gamma_thr_fr": cea["gamma_thr_fr"], "gamma_lib": GAMMA_LIB}
            lk = {k: lrekit_1d(g, eps, mw, tc) for k, g in gam.items()}
            key = (src, round(eps, 3), round(rt, 7))
            if key not in contour_cache:
                ct = truncated_contour(pts, rt, eps)
                ct["eta_div_2d"] = {k: divergence_loss_2d(ct, g) for k, g in (("gamma_ch_eq", cea["gamma_ch_eq"]), ("gamma_thr_fr", cea["gamma_thr_fr"]))}
                ct["eta_div_conical_lip"] = conical_divergence_factor(ct["lip_angle_rad"])
                contour_cache[key] = ct
            ct = contour_cache[key]
            eta2d = divergence_loss_2d(ct, cea["gamma_ch_eq"])
            eta_con = ct["eta_div_conical_lip"]

            meas = {
                "CF_vac": c["vacuum_thrust_coefficient"]["value"],
                "Isp_vac_s": c["vacuum_isp"]["value"],
                "cstar_m_s": c["cstar"]["value"],
                "eta_cstar_pct": c["cstar_efficiency"]["value"],
                "eta_CF_pct": c["vacuum_thrust_coefficient_efficiency"]["value"],
                "eta_Isp_pct": c["vacuum_isp_efficiency"]["value"],
            }
            rep_ode = {"CF_vac": meas["CF_vac"] / (meas["eta_CF_pct"] / 100), "Isp_vac_s": meas["Isp_vac_s"] / (meas["eta_Isp_pct"] / 100),
                       "cstar_m_s": meas["cstar_m_s"] / (meas["eta_cstar_pct"] / 100)}

            preds = {
                "CEA_eq": cea["eq"], "CEA_fr": cea["fr"],
                "LREKit_1D_gamma_ch_eq": lk["gamma_ch_eq"], "LREKit_1D_gamma_thr_fr": lk["gamma_thr_fr"], "LREKit_1D_gamma_lib": lk["gamma_lib"],
                "LREKit_1D_gamma_ch_eq_x_div2d": {"CF_vac": lk["gamma_ch_eq"]["CF_vac"] * eta2d, "Isp_vac_s": lk["gamma_ch_eq"]["Isp_vac_s"] * eta2d, "cstar_m_s": lk["gamma_ch_eq"]["cstar_m_s"]},
                "CEA_eq_x_div2d": {"CF_vac": cea["eq"]["CF_vac"] * eta2d, "Isp_vac_s": cea["eq"]["Isp_vac_s"] * eta2d, "cstar_m_s": cea["eq"]["cstar_m_s"]},
                "CEA_eq_x_divconical": {"CF_vac": cea["eq"]["CF_vac"] * eta_con, "Isp_vac_s": cea["eq"]["Isp_vac_s"] * eta_con, "cstar_m_s": cea["eq"]["cstar_m_s"]},
            }
            deltas = {}
            for k, p in preds.items():
                if p is None:
                    deltas[k] = {"CF_vac": None, "Isp_vac_s": None, "cstar_m_s": None, "eta_cstar_pp": None,
                                 "note": "CEA frozen run failed (exit temperature below thermo range)"}
                    continue
                deltas[k] = {"CF_vac": pct(p["CF_vac"], meas["CF_vac"]), "Isp_vac_s": pct(p["Isp_vac_s"], meas["Isp_vac_s"]),
                             "cstar_m_s": pct(p["cstar_m_s"], meas["cstar_m_s"]),
                             # predicted eta_c* is 100 % (no combustion-loss model): delta in percentage points
                             "eta_cstar_pp": 100.0 - meas["eta_cstar_pct"]}
            eta_cstar_ours = 100.0 * meas["cstar_m_s"] / cea["eq"]["cstar_m_s"]
            tdk = c.get("tdk_blm_laminar") or {}
            tdk_d = None
            if tdk.get("predicted_vacuum_thrust_coefficient"):
                tdk_d = {
                    "CF_vac": pct(tdk["predicted_vacuum_thrust_coefficient"]["value"], meas["CF_vac"]),
                    "Isp_vac_s_adjusted": pct(tdk["isp_tdk_blm_laminar_adjusted"]["value"], meas["Isp_vac_s"]),
                    "Isp_vac_s_unadjusted": pct(tdk["isp_tdk_blm_laminar"]["value"], meas["Isp_vac_s"]),
                    "cstar_m_s": pct(tdk["predicted_cstar"]["value"], meas["cstar_m_s"]),
                    "tdk_ode_isp_vs_cea_eq_pct": pct(cea["eq"]["Isp_vac_s"], tdk["isp_ode"]["value"]),
                    "tdk_div_loss_moc_vs_odk_pct": 100 * (1 - tdk["isp_moc"]["value"] / tdk["isp_odk"]["value"]),
                    "tdk_kinetic_loss_odk_vs_ode_pct": 100 * (1 - tdk["isp_odk"]["value"] / tdk["isp_ode"]["value"]),
                    "tdk_bl_loss_blm_vs_moc_pct": 100 * (1 - tdk["isp_tdk_blm_laminar"]["value"] / tdk["isp_moc"]["value"]),
                }
            results["cases"].append({
                "source": src, "reading": c["reading"], "configuration": c["configuration"],
                "Pce_MPa": pce / 1e6, "OF": mr, "eps": eps, "Rt_m": rt,
                "cea": cea, "lrekit_1d": lk,
                "divergence": {"eta_div_2d_gamma_ch_eq": eta2d, "eta_div_conical_lip": eta_con, "lip_angle_deg": math.degrees(ct["lip_angle_rad"]),
                               "contour_length_m": ct["Ln"], "contour_exit_radius_m": ct["Re"]},
                "measured": meas, "report_implied_ODE": rep_ode,
                "cea_eq_vs_report_ODE_pct": {k: pct(cea["eq"][k], rep_ode[k]) for k in rep_ode},
                "eta_cstar_recomputed_with_CEA_eq_pct": eta_cstar_ours,
                "predicted": preds, "delta_pct": deltas, "tdk_delta_pct": tdk_d,
            })

    # ------------------------------------------------------------- wall pressure
    wp_rows = []
    def add_wall(src, reading, pce, mr, rt, points):
        cea = cea_point(src, pce, mr, 1000.0)
        for p in points:
            e = p["area_ratio"]; m = p["p_over_pce"]
            row = {"source": src, "reading": reading, "OF": mr, "eps": e, "meas": m,
                   "LREKit_gamma_thr_fr": lrekit_pw(cea["gamma_thr_fr"], e),
                   "LREKit_gamma_ch_eq": lrekit_pw(cea["gamma_ch_eq"], e),
                   "LREKit_gamma_exit_fr": lrekit_pw(cea["gamma_exit_fr"], e),
                   "LREKit_gamma_lib": lrekit_pw(GAMMA_LIB, e),
                   "CEA_fr": cea_pw_over_pc(src, pce, mr, e, 1),
                   "CEA_eq": cea_pw_over_pc(src, pce, mr, e, 0),
                   "gammas": {k: cea[k] for k in ("gamma_ch_eq", "gamma_thr_fr", "gamma_exit_fr")}}
            wp_rows.append(row)

    d25 = docs["tp2725"]; w = d25["wall_static_pressure"]
    c112 = next(c for c in d25["cases"] if c["reading"] == w["reading"])
    add_wall("tp2725", 112, c112["chamber_pressure_effective"]["si"], c112["mixture_ratio"]["value"], 0.0127,
             [{"area_ratio": p["area_ratio"], "p_over_pce": p["pw_over_pce"]} for p in w["points"]])
    for c in docs["tp3576"]["cases"]:
        add_wall("tp3576", c["reading"], c["chamber_pressure_effective"]["si"], c["mixture_ratio"]["value"],
                 math.sqrt(c["throat_area"]["si"] / math.pi), c["wall_static_pressure"]["points"])

    models = ["LREKit_gamma_thr_fr", "LREKit_gamma_ch_eq", "LREKit_gamma_exit_fr", "LREKit_gamma_lib", "CEA_fr", "CEA_eq"]
    def stats(rows):
        out = {}
        for mdl in models:
            e = np.array([pct(r[mdl], r["meas"]) for r in rows])
            i = int(np.argmax(np.abs(e)))
            out[mdl] = {"n": len(e), "bias_pct": float(e.mean()), "rms_pct": float(np.sqrt((e ** 2).mean())),
                        "max_abs_local_pct_signed": float(e[i]), "at_eps": rows[i]["eps"], "at_reading": rows[i]["reading"]}
        return out
    groups = {
        "tp2725_reading112": [r for r in wp_rows if r["source"] == "tp2725"],
        "tp3576_1025": [r for r in wp_rows if r["source"] == "tp3576" and r["reading"] < 600],
        "tp3576_440": [r for r in wp_rows if r["source"] == "tp3576" and r["reading"] > 600],
        "tp3576_1025_eps_le_388": [r for r in wp_rows if r["source"] == "tp3576" and r["reading"] < 600 and r["eps"] <= 388],
        "tp3576_1025_eps_ge_500": [r for r in wp_rows if r["source"] == "tp3576" and r["reading"] < 600 and r["eps"] >= 500],
    }
    results["wall_pressure"] = {"rows": wp_rows, "stats": {g: stats(rs) for g, rs in groups.items()},
                                "error_definition": "local error = (pred - meas)/meas * 100 on p_w/P_c,e; bias = mean, rms = root-mean-square, max = largest |error| with sign"}

    # ------------------------------------------------------------- extension inviscid gain (Table IV)
    cea112 = cea_point("tp2725", c112["chamber_pressure_effective"]["si"], 3.84, 1000.0)
    def integ(fun, a=427.5, b=1025.0, n=400):
        x = np.geomspace(a, b, n); y = np.array([fun(e) for e in x])
        return float(np.trapezoid(y, x))
    gain = {
        "measured_pressure_integral_dCF": {"value": 0.06519, "origin": "derived_by_author", "locator": "TP-2725 PDF p23 Table IV"},
        "LREKit_gamma_thr_fr": integ(lambda e: lrekit_pw(cea112["gamma_thr_fr"], e)),
        "LREKit_gamma_ch_eq": integ(lambda e: lrekit_pw(cea112["gamma_ch_eq"], e)),
        "LREKit_gamma_exit_fr": integ(lambda e: lrekit_pw(cea112["gamma_exit_fr"], e)),
        "CEA_fr": integ(lambda e: cea_pw_over_pc("tp2725", c112["chamber_pressure_effective"]["si"], 3.84, e, 1), n=60),
        "CEA_eq": integ(lambda e: cea_pw_over_pc("tp2725", c112["chamber_pressure_effective"]["si"], 3.84, e, 0), n=60),
        "note": "dCF_V from eps 427.5 to 1025 equals the integral of p_w/P_c,e d(eps) in quasi-1-D flow; reading 112 conditions (O/F 3.84).",
    }
    gain["delta_pct_vs_measured_integral"] = {k: pct(v, 0.06519) for k, v in gain.items() if isinstance(v, float)}
    results["extension_gain"] = gain

    # eps sensitivity for TP-2725 (1030 printed vs 1025 from contour)
    cs = cea_point("tp2725", c112["chamber_pressure_effective"]["si"], 3.84, 1025.0)
    results["eps_1030_vs_1025_sensitivity_reading112"] = {
        "CEA_eq_CF_1030": next(r for r in results["cases"] if r["reading"] == 112)["cea"]["eq"]["CF_vac"],
        "CEA_eq_CF_1025": cs["eq"]["CF_vac"],
    }
    results["meta"]["runtime_s"] = time.time() - t0
    return results


# ----------------------------------------------------------------- outputs
def summarise(results):
    cases = results["cases"]
    keys = ["CEA_eq", "CEA_fr", "LREKit_1D_gamma_ch_eq", "LREKit_1D_gamma_thr_fr", "LREKit_1D_gamma_lib", "CEA_eq_x_div2d", "CEA_eq_x_divconical", "LREKit_1D_gamma_ch_eq_x_div2d"]
    summ = {}
    for grp, sel in {"tp2725_1030": lambda c: c["source"] == "tp2725" and c["eps"] > 1000,
                     "tp2725_427.5": lambda c: c["source"] == "tp2725" and c["eps"] < 1000,
                     "tp3576_1025": lambda c: c["source"] == "tp3576" and c["eps"] > 1000,
                     "tp3576_440": lambda c: c["source"] == "tp3576" and c["eps"] < 1000}.items():
        cs = [c for c in cases if sel(c)]
        summ[grp] = {"n": len(cs)}
        for k in keys:
            for q in ("CF_vac", "Isp_vac_s", "cstar_m_s"):
                v = np.array([c["delta_pct"][k][q] for c in cs if c["delta_pct"][k][q] is not None])
                summ[grp][f"{k}:{q}"] = {"n": int(len(v)), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        td = [c["tdk_delta_pct"] for c in cs if c["tdk_delta_pct"]]
        if td:
            for q in ("CF_vac", "Isp_vac_s_adjusted", "cstar_m_s"):
                v = np.array([t[q] for t in td])
                summ[grp][f"TDK:{q}"] = {"n": len(td), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    results["group_summary"] = summ
    return results


def write_md(results):
    L = []
    a = L.append
    a("# N3 - NASA hot-fire nozzle performance vs LREKit (TP-2725, TP-3576)")
    a("")
    a("Generated by `" + results["meta"]["command"] + "` (MEASURED: every number below comes from that run). Assessment only; nothing was tuned.")
    a("")
    a("Sources: TP-2725 (sha256 `" + results["meta"]["sources"]["tp2725"]["sha256"][:12] + "`), TP-3576 (sha256 `" + results["meta"]["sources"]["tp3576"]["sha256"][:12] + "`); transcriptions `tests/experiments/validation/nasa_hotfire/data/*.json`, state TRANSCRIBED_AGENT_REVIEWED_NOT_OWNER_REVIEWED. TP-2725 is one campaign with TP-2726/TP-2720; TP-3576 re-tests the same contour. Treat as two related groups, not 22 independent points.")
    a("")
    a("Delta = (pred - meas)/meas x 100, signed. Predictors at reported P_c,e, O/F, nominal exit area ratio, vacuum. Primary LREKit gamma = CEA equilibrium chamber gamma (declared before comparison).")
    a("")
    a("## 1. Vacuum C_F deltas (%)")
    a("")
    a("| src | rdg | eps | Pc MPa | O/F | C_F meas | CEA eq | CEA fr | LK g_ch,eq | LK g_thr,fr | LK g=1.26 | CEA eq x eta_div2d | TDK/BLM lam |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results["cases"]:
        d = c["delta_pct"]; t = c["tdk_delta_pct"]
        a(f"| {c['source']} | {c['reading']} | {c['eps']:g} | {c['Pce_MPa']:.3f} | {c['OF']:.2f} | {c['measured']['CF_vac']:.3f} | "
          f"{d['CEA_eq']['CF_vac']:+.2f} | {fmt(d['CEA_fr']['CF_vac'])} | {d['LREKit_1D_gamma_ch_eq']['CF_vac']:+.2f} | {d['LREKit_1D_gamma_thr_fr']['CF_vac']:+.2f} | "
          f"{d['LREKit_1D_gamma_lib']['CF_vac']:+.2f} | {d['CEA_eq_x_div2d']['CF_vac']:+.2f} | {'' if not t else format(t['CF_vac'], '+.2f')} |")
    a("")
    a("## 2. Vacuum Isp deltas (%) and c* efficiency")
    a("")
    a("Measured Isp includes the c* (combustion) loss; the ideal predictors do not, so Isp delta = nozzle-model error + (100 - eta_c*). eta_c* columns: report value, and recomputed as c*_meas/c*_CEA,eq. Predicted eta_c* is 100 % for every LREKit/CEA path, so its delta is (100 - eta_c*,meas) percentage points.")
    a("")
    a("| src | rdg | Isp meas s | CEA eq | CEA fr | LK g_ch,eq | LK g_thr,fr | CEA eq x eta_div2d | TDK adj. | c* delta CEA eq | eta_c* rep % | eta_c* ours % | TDK c* |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results["cases"]:
        d = c["delta_pct"]; t = c["tdk_delta_pct"]
        a(f"| {c['source']} | {c['reading']} | {c['measured']['Isp_vac_s']:.1f} | {d['CEA_eq']['Isp_vac_s']:+.2f} | {fmt(d['CEA_fr']['Isp_vac_s'])} | "
          f"{d['LREKit_1D_gamma_ch_eq']['Isp_vac_s']:+.2f} | {d['LREKit_1D_gamma_thr_fr']['Isp_vac_s']:+.2f} | {d['CEA_eq_x_div2d']['Isp_vac_s']:+.2f} | "
          f"{'' if not t else format(t['Isp_vac_s_adjusted'], '+.2f')} | {d['CEA_eq']['cstar_m_s']:+.2f} | {c['measured']['eta_cstar_pct']:.1f} | {c['eta_cstar_recomputed_with_CEA_eq_pct']:.1f} | {'' if not t else format(t['cstar_m_s'], '+.2f')} |")
    a("")
    a("## 3. Group means (min..max) of deltas, %")
    a("")
    a("CEA fr excludes reading 124 (CEA frozen run failed). LK g=1.26 is LREKit's library LOX/LH2 gamma.")
    a("")
    a("| group | n | CEA eq C_F | CEA fr C_F | LK g_ch,eq C_F | LK g_thr,fr C_F | LK g=1.26 C_F | CEA eq x div2d C_F | CEA eq x divcon C_F | CEA eq Isp | CEA eq x div2d Isp | TDK C_F | TDK adj Isp |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    def f(s):
        return f"{s['mean']:+.2f} ({s['min']:+.2f}..{s['max']:+.2f})"
    for g, s in results["group_summary"].items():
        a(f"| {g} | {s['n']} | {f(s['CEA_eq:CF_vac'])} | {f(s['CEA_fr:CF_vac'])} | {f(s['LREKit_1D_gamma_ch_eq:CF_vac'])} | {f(s['LREKit_1D_gamma_thr_fr:CF_vac'])} | {f(s['LREKit_1D_gamma_lib:CF_vac'])} | {f(s['CEA_eq_x_div2d:CF_vac'])} | {f(s['CEA_eq_x_divconical:CF_vac'])} | "
          f"{f(s['CEA_eq:Isp_vac_s'])} | {f(s['CEA_eq_x_div2d:Isp_vac_s'])} | {f(s['TDK:CF_vac']) if 'TDK:CF_vac' in s else ''} | {f(s['TDK:Isp_vac_s_adjusted']) if 'TDK:Isp_vac_s_adjusted' in s else ''} |")
    a("")
    a("## 4. Ideal reference check: CEA_eq vs the report's own ODE (implied = value/efficiency), %")
    a("")
    a("| src | rdg | C_F | Isp | c* | TDK-ODE Isp (TP-2725) |")
    a("|---|---|---|---|---|---|")
    for c in results["cases"]:
        r = c["cea_eq_vs_report_ODE_pct"]; t = c["tdk_delta_pct"]
        a(f"| {c['source']} | {c['reading']} | {r['CF_vac']:+.2f} | {r['Isp_vac_s']:+.2f} | {r['cstar_m_s']:+.2f} | {'' if not t else format(t['tdk_ode_isp_vs_cea_eq_pct'], '+.2f')} |")
    a("")
    a("## 5. Divergence factors (LREKit) vs TDK MOC divergence loss")
    a("")
    a("| src | config | eps | lip angle deg (last contour segment) | eta_div_2d (divergence_loss_2d) | eta_div conical (1+cos a)/2 | TDK div loss % (1-MOC/ODK, Isp) |")
    a("|---|---|---|---|---|---|---|")
    seen = set()
    for c in results["cases"]:
        k = (c["source"], c["eps"], round(c["Rt_m"], 6))
        if k in seen:
            continue
        seen.add(k)
        tdk = [x["tdk_delta_pct"]["tdk_div_loss_moc_vs_odk_pct"] for x in results["cases"] if (x["source"], x["eps"]) == (c["source"], c["eps"]) and x["tdk_delta_pct"]]
        tdks = f"{min(tdk):.2f}..{max(tdk):.2f}" if tdk else "n/a"
        dv = c["divergence"]
        a(f"| {c['source']} | {c['configuration']} | {c['eps']:g} | {dv['lip_angle_deg']:.2f} | {dv['eta_div_2d_gamma_ch_eq']:.5f} (loss {100*(1-dv['eta_div_2d_gamma_ch_eq']):.2f} %) | {dv['eta_div_conical_lip']:.5f} (loss {100*(1-dv['eta_div_conical_lip']):.2f} %) | {tdks} |")
    a("")
    a("TP-2725 text (PDF p8-p9): TDK divergence loss 0.60-0.84 % (full), 2.8 % (truncated, reading 137); kinetic 1.3-2.89 % / 1.6 %; laminar BL 2.3-2.9 % / 1.9 %. LREKit models none of the kinetic or BL terms.")
    a("")
    a("## 6. Wall static pressure p_w/P_c,e vs 1-D isentropic area-Mach")
    a("")
    a("Local error = (pred - meas)/meas, %. LK = `mach_from_area_ratio` + `isentropic_pressure_ratio` at constant gamma; CEA = RocketCEA 1-D with variable properties (get_PcOvPe).")
    a("")
    a("Reference: TP-2725 reports TDK/BLM (2-D, kinetics, displaced contour) wall pressures within about +/-5 % of measured over most of the nozzle (15 % low at eps 12 and 1000; PDF p9, p11). No TDK wall pressures are tabulated, so no TDK row appears below.")
    a("")
    a("Reading the table: every 1-D prediction is 30-80 % LOW on the wall from eps 100 to 975, on both campaigns (laminar 2.5 MPa and turbulent 12-16 MPa). The variable-property CEA 1-D curves, which are the best 1-D thermodynamics available, are the furthest off (about -60 to -70 %). The smaller error of constant gamma_ch,eq is compensation (a gamma too low for the cold expanded gas raises p/Pc), not better physics. INFERENCE: wall pressure in this Rao bell is a 2-D quantity (wall flow recompresses as the contour turns from 39.4 deg to 8 deg) plus boundary-layer displacement; a quasi-1-D area-Mach relation evaluated with the geometric area ratio is not a valid wall-pressure model here.")
    a("")
    a("| group | n | model | bias % | RMS % | max local % (eps, rdg) |")
    a("|---|---|---|---|---|---|")
    for g, st in results["wall_pressure"]["stats"].items():
        for m, s in st.items():
            a(f"| {g} | {s['n']} | {m} | {s['bias_pct']:+.1f} | {s['rms_pct']:.1f} | {s['max_abs_local_pct_signed']:+.1f} ({s['at_eps']:g}, {s['at_reading']}) |")
    a("")
    eg = results["extension_gain"]
    a("## 7. Extension inviscid thrust gain, eps 427.5 -> 1025 (reading 112)")
    a("")
    a(f"Measured-pressure integral (TP-2725 Table IV, derived_by_author): dC_F = 0.06519. For reference, TP-2725 PDF p10 gives the TDK-predicted inviscid gain at O/F 4.29 as 62.34 N against 82.69 N from measured pressures (-24.6 %, author_computed vs derived_by_author).")
    a("")
    a("| model | dC_F | delta % |")
    a("|---|---|---|")
    for k, v in eg["delta_pct_vs_measured_integral"].items():
        a(f"| {k} | {eg[k]:.5f} | {v:+.1f} |")
    a("")
    s = results["eps_1030_vs_1025_sensitivity_reading112"]
    a(f"Area-ratio ambiguity (TP-2725 1030 printed vs 1025 from contour): CEA_eq C_F {s['CEA_eq_CF_1030']:.4f} vs {s['CEA_eq_CF_1025']:.4f} ({pct(s['CEA_eq_CF_1025'], s['CEA_eq_CF_1030']):+.3f} %).")
    a("")
    a("## Caveats")
    a("")
    a("- P_c,e is not a raw measurement. TP-3576 calibrates it with TDK C_F at eps 10.7/4 (Eqs. 3-5), and TP-2725 takes it from TP-2720. The C_F vs c* split therefore carries a model-based calibration; Isp = F/(mdot g) is the least-processed observable.")
    a("- TP-2725 printed C_F, c* and Isp are not mutually consistent through one throat area (implied A_t 5.05-5.17 cm2 vs 5.067 geometric); see tp2725.json transcription_notes.")
    a("- TP-3576 LOX was 107-122 K, not the 90.17 K of RocketCEA's 'LOX' card; see section 4 for the size of that inlet-enthalpy bias.")
    a("- No viscous drag, kinetics or combustion-loss model is applied; the residual after divergence is reported, not corrected.")
    (OUT / "n3_results.md").write_text("\n".join(L) + "\n")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED = "#191919", "#666666"
    C1, C2, C3 = "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    rows = results["wall_pressure"]["rows"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    groups = [("TP-3576 1025:1 (7 readings, 12.3-16.4 MPa)", lambda r: r["source"] == "tp3576" and r["reading"] < 600, C1, "o"),
              ("TP-3576 440:1 (3 readings)", lambda r: r["source"] == "tp3576" and r["reading"] > 600, C2, "s"),
              ("TP-2725 reading 112 (2.48 MPa)", lambda r: r["source"] == "tp2725", C3, "D")]
    for lab, sel, col, mk in groups:
        rs = [r for r in rows if sel(r)]
        ax.plot([r["eps"] for r in rs], [r["meas"] for r in rs], ls="none", marker=mk, ms=6, mfc=col, mec="white", mew=0.8, color=col, label="measured, " + lab, zorder=3)
        ax2.plot([r["eps"] for r in rs], [pct(r["LREKit_gamma_thr_fr"], r["meas"]) for r in rs], ls="none", marker=mk, ms=5, mfc=col, mec="white", mew=0.6, zorder=3)

    ref = next(r for r in rows if r["reading"] == 577)
    e = np.geomspace(80, 1100, 200)
    g = ref["gammas"]
    ax.plot(e, [lrekit_pw(g["gamma_thr_fr"], x) for x in e], color=INK, lw=2, label=f"LREKit 1-D, gamma_thr,fr = {g['gamma_thr_fr']:.3f} (rdg 577)")
    ax.plot(e, [lrekit_pw(g["gamma_ch_eq"], x) for x in e], color=INK, lw=1.5, ls="--", label=f"LREKit 1-D, gamma_ch,eq = {g['gamma_ch_eq']:.3f} (rdg 577)")
    ax.plot(e, [lrekit_pw(g["gamma_exit_fr"], x) for x in e], color=MUTED, lw=1.5, ls=":", label=f"LREKit 1-D, gamma_exit,fr = {g['gamma_exit_fr']:.3f} (rdg 577)")
    cf = [r for r in rows if r["reading"] == 577]
    ax.plot([r["eps"] for r in cf], [r["CEA_fr"] for r in cf], color=MUTED, lw=1.5, ls="-.", label="RocketCEA 1-D frozen, variable cp (rdg 577)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel("wall static pressure / P_c,e")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False); ax2.spines[s].set_visible(False)
    ax.legend(fontsize=7.2, frameon=False, loc="lower left")
    ax.set_title("N3: nozzle wall pressure vs 1-D isentropic prediction", fontsize=10, color=INK, loc="left")

    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_ylabel("LREKit (gamma_thr,fr) error, %\n(pred - meas)/meas")
    ax2.set_xlabel("area ratio A/A* (log scale)")
    ax2.grid(True, which="major", color="#e6e6e6", lw=0.6); ax2.set_axisbelow(True)
    fig.text(0.01, 0.005, "Lines evaluated at reading 577 gammas; lower panel uses each reading's own CEA frozen throat gamma. Data: TP-3576 Table III, TP-2725 Table IV.",
             fontsize=6.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "n3_wall_pressure.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = summarise(run())
    (OUT / "n3_results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    write_md(res)
    plot(res)
    print(f"wrote {OUT/'n3_results.json'}, n3_results.md, n3_wall_pressure.png in {res['meta']['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
