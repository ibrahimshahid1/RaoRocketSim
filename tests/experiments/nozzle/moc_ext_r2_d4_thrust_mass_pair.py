"""R2-D4 (algebra): consistent thrust and mass-flow closure lambda = eta_m C_D for the forward-replay MOC values.

Opt-in rev2 diagnostic (work package B3). Reads rev1 E04 and E09c result.json (read-only); the 1-D thrust-coefficient
primitive lrekit.core.gas_dynamics.thrust_coefficient is imported read-only and located by file:line.
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d4_thrust_mass_pair
"""

from __future__ import annotations

import inspect
import json
import math
import time

from tests.experiments.nozzle import moc_ext_e00_common as C
from tests.experiments.nozzle.moc_ext_r2_d1_tdk_factor import write_result

E04 = C.OUT_ROOT / "e04" / "result.json"
E09C = C.OUT_ROOT / "e09c" / "result.json"
H5 = C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/verify_H5_refuter/closure_check.json"
P0_OVER_PA = (20.0, 50.0, 100.0)
TOL = 1e-12
VARIANTS = ("V0", "V3")


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(b))


def mdot_1d_ideal(g):
    """pi rho* a* Rt^2 in rho0 sqrt(R T0) units (BoundedNet.massflow convention)."""
    return math.pi * (2.0 / (g + 1.0)) ** (1.0 / (g - 1.0)) * math.sqrt(g * 2.0 / (g + 1.0))


def closure(cf_moc, cf_1d, cd, eps, pa_over_pc):
    """lambda = CF_MOC/CF_1D, eta_m = lambda/C_D, CF(pa) = eta_m C_D CF_1D - eps pa/pc, mdot/mdot_1D = C_D."""
    lam = cf_moc / cf_1d
    eta_m = lam / cd
    return {"lambda": lam, "eta_m": eta_m, "cf_pa": eta_m * cd * cf_1d - eps * pa_over_pc,
            "cf_pa_direct": cf_moc - eps * pa_over_pc, "mdot_over_mdot_1d": cd}


def lambda_only_bias(cd):
    """Engine with CF = lambda CF_1D and mdot = pc At/c* (C_D = 1): relative mdot and Isp bias."""
    return {"mdot": 1.0 / cd - 1.0, "isp": cd - 1.0}


def ambient_error(lam, cf_1d, eps, pa_over_pc):
    wrong = lam * (cf_1d - eps * pa_over_pc)
    right = lam * cf_1d - eps * pa_over_pc
    return {"lambda_times_cf1d_amb": wrong, "cf_vac_moc_minus_eps_pa": right, "abs_diff": wrong - right,
            "rel_diff": (wrong - right) / right, "predicted_(1-lambda)*eps*pa": (1.0 - lam) * eps * pa_over_pc}


def primitive_check(gamma, eps):
    from lrekit.core import gas_dynamics as gd
    lines, start = inspect.getsourcelines(gd.thrust_coefficient)
    p_line = start + next(i for i, s in enumerate(lines) if "pressure =" in s)
    Me = gd.mach_from_area_ratio(eps, gamma, supersonic=True)
    pe = gd.isentropic_pressure_ratio(Me, gamma)
    cf_vac = gd.thrust_coefficient(Me, gamma, pe, 0.0, eps)
    rows = []
    for r in P0_OVER_PA:
        pa = 1.0 / r
        a = gd.thrust_coefficient(Me, gamma, pe, pa, eps)
        b = cf_vac - eps * pa
        rows.append({"p0_over_pa": r, "primitive": a, "cf_vac_minus_eps_pa": b, "abs_diff": a - b, "ok": close(a, b)})
    return {"function": f"{C.rel(inspect.getsourcefile(gd.thrust_coefficient))}:{start}",
            "pressure_term_line": f"{C.rel(inspect.getsourcefile(gd.thrust_coefficient))}:{p_line}",
            "Me": Me, "pe_over_p0": pe, "cf_1d_vac": cf_vac, "rows": rows}


def main():
    t0 = time.time()
    e04 = json.load(open(E04))
    e09c = json.load(open(E09C))["metrics"]
    h5 = json.load(open(H5))
    g = float(e04["configuration"]["gamma"])
    eps = float(e04["configuration"]["epsilon"])
    cf_1d = float(e04["metrics"]["cf_1d"])
    prim = primitive_check(g, eps)
    m1d = mdot_1d_ideal(g)
    checks = {"cf_1d_primitive_vs_e04": close(prim["cf_1d_vac"], cf_1d),
              "primitive_cf_pa_identity": all(r["ok"] for r in prim["rows"])}
    vals, h5cmp = {}, {}
    for v in VARIANTS:
        cf = float(e09c[v]["cf"])
        cd_start = float(e09c[v]["C_D"])
        cd_exit = float(e09c[v]["mdot_exit"]) / m1d
        checks[f"{v}_mdot_1d_vs_mdot_start_over_C_D"] = close(m1d, float(e09c[v]["mdot_start"]) / cd_start)
        rec = {"cf_moc_vac": cf, "C_D_start": cd_start, "C_D_exit": cd_exit,
               "start_to_exit_closure": float(e09c["mdot_exit_rel_to_start"][v])}
        for tag, cd in (("start", cd_start), ("exit", cd_exit)):
            cl = closure(cf, cf_1d, cd, eps, 0.0)
            rec["lambda"] = cl["lambda"]
            rec[f"eta_m_{tag}"] = cl["eta_m"]
            rec[f"lambda_only_bias_{tag}"] = lambda_only_bias(cd)
            per_pa = []
            for r in P0_OVER_PA:
                c2 = closure(cf, cf_1d, cd, eps, 1.0 / r)
                per_pa.append({"p0_over_pa": r, "cf_pa_closure": c2["cf_pa"], "cf_pa_direct": c2["cf_pa_direct"],
                               "abs_diff": c2["cf_pa"] - c2["cf_pa_direct"]})
                checks[f"{v}_{tag}_closure_p0pa{int(r)}"] = close(c2["cf_pa"], c2["cf_pa_direct"])
            rec[f"closure_{tag}"] = per_pa
        rec["ambient"] = [dict(ambient_error(rec["lambda"], cf_1d, eps, 1.0 / r), p0_over_pa=r) for r in P0_OVER_PA]
        for a in rec["ambient"]:
            checks[f"{v}_ambient_identity_p0pa{int(a['p0_over_pa'])}"] = close(a["abs_diff"],
                                                                               a["predicted_(1-lambda)*eps*pa"])
        vals[v] = rec
        hv = h5[v]
        pairs = {"lambda": (rec["lambda"], hv["lambda"]), "C_D_start": (cd_start, hv["C_D_start"]),
                 "C_D_exit": (cd_exit, hv["C_D_exit"]), "lambda_over_C_D_exit": (rec["eta_m_exit"],
                                                                                  hv["lambda_over_C_D_exit"]),
                 "mdot_bias": (rec["lambda_only_bias_exit"]["mdot"], hv["engine_mdot_bias_if_lambda_replaces_eta_CF"]),
                 "isp_bias": (rec["lambda_only_bias_exit"]["isp"], hv["engine_Isp_bias_if_lambda_replaces_eta_CF"])}
        for a in h5["ambient_scaling"]:
            if a["variant"] == v:
                mine = next(x for x in rec["ambient"] if x["p0_over_pa"] == a["p0_over_pa"])
                pairs[f"ambient_abs_diff_{int(a['p0_over_pa'])}"] = (mine["abs_diff"], a["abs_diff"])
        h5cmp[v] = {k: {"mine": m, "h5": h, "abs_diff": m - h, "ok": close(m, h)} for k, (m, h) in pairs.items()}
    checks["h5_cross_check"] = all(x["ok"] for v in h5cmp.values() for x in v.values())
    vals["lambda_change_V3_vs_V0"] = vals["V3"]["lambda"] / vals["V0"]["lambda"] - 1.0
    vals["eta_m_exit_change_V3_vs_V0"] = vals["V3"]["eta_m_exit"] / vals["V0"]["eta_m_exit"] - 1.0
    vals["eta_m_start_change_V3_vs_V0"] = vals["V3"]["eta_m_start"] / vals["V0"]["eta_m_start"] - 1.0
    ok = all(checks.values())
    result = {
        "status": "PASS" if ok else "FAIL",
        "evidence_class": "algebra (identities and reproductions from recorded rev1 values)",
        "labels": ["DIAGNOSTIC", "no engine code changed"],
        "hypotheses": {"identities_and_reproductions": {"criterion": f"|a - b| <= {TOL} max(1, |b|)",
                                                        "result": "PASS" if ok else "FAIL",
                                                        "failed": [k for k, v in checks.items() if not v]}},
        "definitions": {"lambda": "CF_MOC,vac / CF_1D,vac (both normalised by p0 At)",
                        "C_D": "mdot / (pi rho* a* Rt^2); start = start-line flux, exit = exit-plane flux",
                        "eta_m": "lambda / C_D (thrust per unit mass flow relative to ideal 1-D)",
                        "closure": "CF(pa) = eta_m C_D CF_1D,vac - eps pa/pc with mdot = C_D pc At / c*",
                        "lambda_only": "CF = lambda CF_1D and mdot = pc At/c*: mdot bias 1/C_D - 1, Isp bias C_D - 1",
                        "ambient_error": "lambda (CF_1D,vac - eps pa/pc) - (lambda CF_1D,vac - eps pa/pc) = "
                                         "(1 - lambda) eps pa/pc"},
        "inputs_used": {"gamma": g, "epsilon": eps, "cf_1d_vac": cf_1d, "mdot_1d_ideal": m1d},
        "metrics": {"variants": vals, "primitive": prim, "h5_cross_check": h5cmp, "checks": checks},
        "not_established": "Which closure an engine model adopts; physical C_D or thrust; values beyond this one "
                           "constant-gamma Nozzle-B wall.",
    }
    out = write_result("r2_d4", __file__, t0, {E04: None, E09C: None, H5: None}, result)
    print("R2-D4", out["status"], [k for k, v in checks.items() if not v])
    return out


if __name__ == "__main__":
    main()
