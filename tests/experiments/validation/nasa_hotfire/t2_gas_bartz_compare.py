"""T2 (gas side): LREKit Bartz h_g vs Back, Massier & Gier (JPL TR 32-415, 1965).

Assessment only: LREKit's Bartz implementation is called unchanged, with no
tuned constants. Inputs come from the transcribed source record
``data/back_massier_gier_1965.json`` (page locators in that file).

How each Bartz input is set (Bartz 1957 simple equation, as LREKit codes it):

* Dt = 1.803 in, r_c = 1.800 in (throat radius of curvature), At/A = 1/(A/A*)
  from the Fig. 3 plug table.
* Pc = measured stagnation pressure p_t; Tc = measured T_t0.
* c* = ideal one-dimensional c* of a perfect gas at T_t0 with the report's
  gamma (Fig. 12 legend) and R_air = 287.05 J/(kg K).  Bartz uses the
  theoretical c*; the measured-flow c* = p_t A*/mdot is run as a sensitivity.
* cp, mu, Pr of AIR at T_t0 (Bartz evaluates these at stagnation; sigma carries
  the film-temperature correction).  Source: Incropera & DeWitt, Fundamentals
  of Heat and Mass Transfer, Table A.4 (air at 1 atm), linear interpolation.
  These table values were entered from the standard table, not read from a
  held copy; they are cross-checked below against Sutherland's law (mu) and
  against cp and mu implied by the report's own Table B-3 columns.
* Local Mach: 1-D isentropic from A/A* (subsonic upstream of z/L = 0.603,
  supersonic downstream), as Bartz prescribes.  Mach from the tabulated T_e
  (measured p/p_t) is a sensitivity.
* T_wg = measured gas-side wall temperature at each station (in sigma).
* omega = 0.6 (LREKit default; gives Bartz's classic 0.68/0.12 exponents).

Run:  .venv-jax/bin/python tests/experiments/validation/nasa_hotfire/t2_gas_bartz_compare.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from lrekit.components.cooling.screens import bartz_heat_transfer_coefficient  # noqa: E402
from lrekit.components.cooling.correlations import bartz_applicability  # noqa: E402
from lrekit.core.gas_dynamics import mach_from_area_ratio  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "back_massier_gier_1965.json"
OUTDIR = REPO / "builds" / "nasa_hotfire_validation_2026-12-05"

IN = 0.0254
R_AIR = 287.05  # J/(kg K)
H_SI = 1055.05585262 / IN**2 * 1.8  # BTU/(s in^2 F) -> W/(m^2 K)

# Incropera & DeWitt Table A.4, air at 1 atm: T [K], cp [kJ/(kg K)], mu [1e-7 N s/m^2], Pr
AIR_A4 = np.array([
    [500, 1.030, 270.1, 0.684],
    [550, 1.040, 288.4, 0.683],
    [600, 1.051, 305.8, 0.685],
    [650, 1.063, 322.5, 0.690],
    [700, 1.075, 338.8, 0.695],
    [750, 1.087, 354.6, 0.702],
    [800, 1.099, 369.8, 0.709],
    [850, 1.110, 384.3, 0.716],
    [900, 1.121, 398.1, 0.720],
    [950, 1.131, 411.3, 0.723],
    [1000, 1.141, 424.4, 0.726],
    [1100, 1.159, 449.0, 0.728],
    [1200, 1.175, 473.0, 0.728],
])

GAMMA_BY_T0_R = [(1030.0, 1.380), (1500.0, 1.345), (2000.0, 1.328)]  # Fig. 12 legend


def air_props(T_K: float) -> tuple[float, float, float]:
    cp = np.interp(T_K, AIR_A4[:, 0], AIR_A4[:, 1]) * 1e3
    mu = np.interp(T_K, AIR_A4[:, 0], AIR_A4[:, 2]) * 1e-7
    Pr = np.interp(T_K, AIR_A4[:, 0], AIR_A4[:, 3])
    return float(cp), float(mu), float(Pr)


def sutherland_mu(T_K: float) -> float:
    """White, Viscous Fluid Flow: mu0 = 1.716e-5 Pa s at 273.15 K, S = 110.4 K."""
    return 1.716e-5 * (T_K / 273.15) ** 1.5 * (273.15 + 110.4) / (T_K + 110.4)


def gamma_for(T0_R: float) -> float:
    return min(GAMMA_BY_T0_R, key=lambda p: abs(p[0] - T0_R))[1]


def ideal_cstar(gamma: float, T0_K: float) -> float:
    G = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    return math.sqrt(R_AIR * T0_K) / G


def section_of(zl: float) -> str:
    return "convergent" if zl < 0.55 else "throat_region" if zl <= 0.664 else "divergent"


def stats(ratios):
    e = np.asarray(ratios) - 1.0
    if e.size == 0:
        return None
    i = int(np.argmax(np.abs(e)))
    return {"n": int(e.size), "bias": float(e.mean()), "rms": float(math.sqrt((e**2).mean())),
            "max_abs_signed": float(e[i])}


def run_case(doc, tid, *, cstar_mode="ideal", props_mode="A4", mach_mode="area"):
    run = doc["runs"][tid]
    geo = doc["geometry"]
    Dt = geo["throat_diameter"]["si"]
    rc = geo["throat_radius_of_curvature_rc"]["si"]
    Astar = geo["throat_area_A_star"]["si"]
    pt = run["stagnation_pressure"]["si"]
    T0 = run["stagnation_temperature"]["si"]
    T0_R = run["stagnation_temperature"]["value"]
    mdot = run["mass_flow_rate"]["si"]
    gam = gamma_for(T0_R)
    cstar = ideal_cstar(gam, T0) if cstar_mode == "ideal" else pt * Astar / mdot
    cp, mu, Pr = air_props(T0)
    if props_mode == "author_implied":
        s0 = run["stations"][0]  # z/L = 0.133, T_e within 1-2 R of T_t0
        cp_bt = s0["h"]["value"] / (s0["rho_u_e"]["value"] * _st(tid, 0))
        cp = cp_bt * 4186.8
        mu = s0["rho_u_e"]["value"] / _re_in(tid, 0) * 0.45359237 / IN
    area = {(s["z_over_L"]): s["area_ratio_A_over_Astar"] for s in doc["stations"]}
    out = []
    for st in run["stations"]:
        if st["h"] is None or st["flow_separated"] or st["T_w"] is None:
            continue
        zl = st["z_over_L"]
        AR = area[zl]
        if mach_mode == "area":
            if abs(zl - 0.603) < 1e-9:
                M = 1.0
            else:
                M = mach_from_area_ratio(max(AR, 1.0 + 1e-9), gam, supersonic=zl > 0.603)
        else:
            M = math.sqrt(2.0 / (gam - 1.0) * (T0_R / st["T_e"]["value"] - 1.0))
        h = float(bartz_heat_transfer_coefficient(
            M, 1.0 / AR, Dt=Dt, Pc=pt, c_star=cstar, cp=cp, Pr=Pr, mu=mu, gamma=gam,
            Tc=T0, wall_temperature=st["T_w"]["si"], throat_curvature_radius=rc))
        hm = st["h"]["si"]
        out.append({"z_over_L": zl, "plug": st["plug_assumed"], "A_over_Astar": AR, "mach": M,
                    "T_w_K": st["T_w"]["si"], "h_meas": hm, "h_bartz": h, "ratio": h / hm,
                    "section": section_of(zl)})
    meta = {"gamma": gam, "c_star": cstar, "cp": cp, "mu": mu, "Pr": Pr, "Pc": pt, "T0": T0}
    return out, meta


# Report Table B-3 St and (rho u / mu) at the first station, for author-implied properties.
_B3_FIRST = {"275": (2.21e-3, 2.02e5), "278": (2.17e-3, 2.00e5), "262": (2.87e-3, 0.597e5),
             "269": (2.70e-3, 0.790e5), "311": (2.14e-3, 3.73e5), "298": (3.12e-3, 0.683e5)}


def _st(tid, i):
    return _B3_FIRST[tid][0]


def _re_in(tid, i):
    return _B3_FIRST[tid][1]


def summarize(rows):
    by = {k: [r["ratio"] for r in rows if r["section"] == k]
          for k in ("convergent", "throat_region", "divergent")}
    pm = max(rows, key=lambda r: r["h_meas"])
    pp = max(rows, key=lambda r: r["h_bartz"])
    return {
        "peak_meas": {"z_over_L": pm["z_over_L"], "h": pm["h_meas"]},
        "peak_bartz": {"z_over_L": pp["z_over_L"], "h": pp["h_bartz"]},
        "peak_to_peak_ratio": pp["h_bartz"] / pm["h_meas"],
        "throat_station_ratio_z0603": next(r["ratio"] for r in rows if abs(r["z_over_L"] - 0.603) < 1e-9),
        "all": stats([r["ratio"] for r in rows]),
        **{k: stats(v) for k, v in by.items()},
    }


def main():
    doc = json.loads(DATA.read_text())
    OUTDIR.mkdir(parents=True, exist_ok=True)
    geo = doc["geometry"]
    appl = bartz_applicability(Dt=geo["throat_diameter"]["si"],
                               throat_curvature_radius=geo["throat_radius_of_curvature_rc"]["si"],
                               contraction_half_angle_deg=30.0, expansion_half_angle_deg=15.0,
                               includes_chamber=False)
    results = {"source_sha256": doc["header"]["sha256"], "applicability": appl, "runs": {},
               "sensitivity": {}, "property_crosscheck": {}}
    tids = list(doc["runs"])
    for tid in tids:
        rows, meta = run_case(doc, tid)
        results["runs"][tid] = {"inputs": meta, "stations": rows, "summary": summarize(rows),
                                "pt_psia": doc["runs"][tid]["stagnation_pressure"]["value"],
                                "Tt0_R": doc["runs"][tid]["stagnation_temperature"]["value"]}
        sens = {}
        for name, kw in {"cstar_from_measured_mdot": {"cstar_mode": "measured"},
                         "props_author_implied_at_T0": {"props_mode": "author_implied"},
                         "mach_from_tabulated_Te": {"mach_mode": "Te"}}.items():
            r2, m2 = run_case(doc, tid, **kw)
            s2 = summarize(r2)
            sens[name] = {"peak_to_peak_ratio": s2["peak_to_peak_ratio"],
                          "throat_region_bias": s2["throat_region"]["bias"],
                          "all_bias": s2["all"]["bias"], "c_star": m2["c_star"], "cp": m2["cp"], "mu": m2["mu"]}
        results["sensitivity"][tid] = sens
        T0 = meta["T0"]
        _, ma = run_case(doc, tid, props_mode="author_implied")
        results["property_crosscheck"][tid] = {
            "T0_K": T0, "cp_A4": meta["cp"], "cp_author_implied": ma["cp"],
            "mu_A4": meta["mu"], "mu_author_implied": ma["mu"], "mu_sutherland": sutherland_mu(T0),
            "Pr_A4": meta["Pr"]}

    # Pooled metrics: 1500 R turbulent set (269, 275, 278) and all six runs.
    def pooled(ids):
        rows = [r for t in ids for r in results["runs"][t]["stations"]]
        return {k: stats([r["ratio"] for r in rows if k == "all" or r["section"] == k])
                for k in ("all", "convergent", "throat_region", "divergent")}
    results["pooled"] = {"1500R_pt_ge_100psia_[269,275,278]": pooled(["269", "275", "278"]),
                         "all_six_runs": pooled(tids)}

    # Author curve E (their own Bartz evaluation), digitized peaks, vs ours.
    E = doc["author_bartz_curve_digitized"]["points"]
    results["author_curve_E_check"] = {
        "254psia_peak_author": E[0]["h_BTU_s_in2_F"] * H_SI,
        "254psia_peak_ours_test275": results["runs"]["275"]["summary"]["peak_bartz"]["h"],
        "75psia_peak_author": E[2]["h_BTU_s_in2_F"] * H_SI,
        "75psia_peak_ours_test262": results["runs"]["262"]["summary"]["peak_bartz"]["h"],
    }

    # JAX twin parity at the 275 throat station.
    try:
        from lrekit.numerics.jax.thermal import bartz_hg
        m = results["runs"]["275"]["inputs"]
        st = next(r for r in results["runs"]["275"]["stations"] if abs(r["z_over_L"] - 0.603) < 1e-9)
        hj = float(bartz_hg(1.0, 1.0, Dt=geo["throat_diameter"]["si"], Pc=m["Pc"], c_star=m["c_star"],
                            cp=m["cp"], Pr=m["Pr"], mu=m["mu"], gamma=m["gamma"], Tc=m["T0"],
                            wall_temperature=st["T_w_K"],
                            throat_curvature_radius=geo["throat_radius_of_curvature_rc"]["si"]))
        results["jax_parity_275_throat"] = {"numpy": st["h_bartz"], "jax": hj, "rel_diff": hj / st["h_bartz"] - 1}
    except Exception as exc:  # pragma: no cover
        results["jax_parity_275_throat"] = {"error": repr(exc)}

    (OUTDIR / "t2_gas_results.json").write_text(json.dumps(results, indent=1) + "\n")
    write_md(results)
    plot(results, doc)
    print_summary(results)


def fmt_s(s):
    return "n/a" if s is None else f"{s['bias']:+.0%} / {s['rms']:.0%} / {s['max_abs_signed']:+.0%}"


def write_md(res):
    L = ["# T2 gas side: LREKit Bartz vs Back, Massier & Gier (JPL TR 32-415, 1965)", "",
         "Generated by `tests/experiments/validation/nasa_hotfire/t2_gas_bartz_compare.py` "
         "(MEASURED); source record `tests/experiments/validation/nasa_hotfire/data/back_massier_gier_1965.json` "
         f"(sha256 {res['source_sha256'][:12]}).", "",
         "Ratio = h_Bartz / h_meas. Sections: convergent z/L <= 0.512, throat region 0.573-0.664 "
         "(A/A* <= 1.08), divergent z/L >= 0.693. Error cells: bias / RMS / max local error (signed).", "",
         "| Test | p_t psia | T_t0 R | meas peak z/L | Bartz peak z/L | peak/peak | ratio at throat | convergent | throat region | divergent | all |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in res["runs"].items():
        s = r["summary"]
        L.append(f"| {t} | {r['pt_psia']} | {r['Tt0_R']} | {s['peak_meas']['z_over_L']:.3f} | "
                 f"{s['peak_bartz']['z_over_L']:.3f} | {s['peak_to_peak_ratio']:.2f} | "
                 f"{s['throat_station_ratio_z0603']:.2f} | {fmt_s(s['convergent'])} | {fmt_s(s['throat_region'])} | "
                 f"{fmt_s(s['divergent'])} | {fmt_s(s['all'])} |")
    L += ["", "Pooled:", "", "| Set | convergent | throat region | divergent | all |", "|---|---|---|---|---|"]
    for k, p in res["pooled"].items():
        L.append(f"| {k} | {fmt_s(p['convergent'])} | {fmt_s(p['throat_region'])} | {fmt_s(p['divergent'])} | {fmt_s(p['all'])} |")
    L += ["", "Sensitivity of the peak/peak ratio (no constants changed; input choices only):", "",
          "| Test | baseline | c* from measured mdot | cp, mu implied by Table B-3 | M from tabulated T_e |", "|---|---|---|---|---|"]
    for t, s in res["sensitivity"].items():
        L.append(f"| {t} | {res['runs'][t]['summary']['peak_to_peak_ratio']:.2f} | "
                 f"{s['cstar_from_measured_mdot']['peak_to_peak_ratio']:.2f} | "
                 f"{s['props_author_implied_at_T0']['peak_to_peak_ratio']:.2f} | {s['mach_from_tabulated_Te']['peak_to_peak_ratio']:.2f} |")
    e = res["author_curve_E_check"]
    a = res["applicability"]
    L += ["", f"Authors' own Bartz curve (Fig. 15 curve E, digitized peak) vs ours: 254 psia "
          f"{e['254psia_peak_author']:.0f} vs {e['254psia_peak_ours_test275']:.0f} W/(m^2 K); 75 psia "
          f"{e['75psia_peak_author']:.0f} vs {e['75psia_peak_ours_test262']:.0f} W/(m^2 K).", "",
          f"`bartz_applicability`: geometry_state = {a['geometry_state']}, state = {a['state']}, "
          f"Dt/rc = {a['inputs']['diameter_over_curvature']:.3f}, physical_validation = {a['physical_validation']}.", "",
          "Figure: `t2_gas_bartz.png`."]
    (OUTDIR / "t2_gas_results.md").write_text("\n".join(L) + "\n")


def plot(res, doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"275": "#257de0", "278": "#257de0", "262": "#f47230", "269": "#00b894", "311": "#6a4ce2", "298": "#ec4647"}
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 8.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.35, 1.0]})
    for ax in (ax1, ax2):
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.axvline(0.603, color=ink2, lw=1.0, ls=(0, (4, 3)))
    # Top: h vs z/L for the Fig. 15 runs.
    for t, lab, mfc in (("275", "Test 275, 254 psia", "white"), ("278", "Test 278, 251 psia (duplicate)", C["278"]),
                        ("262", "Test 262, 75 psia", "white")):
        rows = res["runs"][t]["stations"]
        z = [r["z_over_L"] for r in rows]
        ax1.plot(z, [r["h_meas"] / 1e3 for r in rows], "o", ms=7, mfc=mfc, mec=C[t], mew=1.6, ls="none",
                 label=f"{lab}: measured")
        if t != "278":
            ax1.plot(z, [r["h_bartz"] / 1e3 for r in rows], "-", color=C[t], lw=2.0,
                     label=f"{lab}: LREKit Bartz")
    E = doc["author_bartz_curve_digitized"]["points"]
    ax1.plot([E[0]["z_over_L"], E[2]["z_over_L"]], [E[0]["h_BTU_s_in2_F"] * H_SI / 1e3, E[2]["h_BTU_s_in2_F"] * H_SI / 1e3],
             "x", color=ink, ms=9, mew=2, ls="none", label="Authors' Bartz curve E peak (Fig. 15, digitized)")
    ax1.set_ylabel("h  [kW/(m² K)]", color=ink)
    ax1.text(0.610, 0.62, "throat\nz/L = 0.603", color=ink2, fontsize=9, va="top", transform=ax1.get_xaxis_transform())
    ax1.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax1.set_title("Back, Massier & Gier (1965) air nozzle: LREKit Bartz h vs measured h", fontsize=11, color=ink, loc="left")
    # Bottom: ratio for all runs.
    for t, r in res["runs"].items():
        rows = r["stations"]
        ax2.plot([q["z_over_L"] for q in rows], [q["ratio"] for q in rows], "o-", color=C[t], ms=5, lw=1.4,
                 mfc="white" if t == "275" else C[t],
                 label=f"{t}: {r['pt_psia']:g} psia, {r['Tt0_R']} R")
    ax2.axhline(1.0, color=ink, lw=1.0)
    ax2.set_ylabel("h_Bartz / h_meas", color=ink)
    ax2.set_xlabel("axial distance ratio z/L  (L = 5.925 in)", color=ink)
    ax2.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax2.set_xlim(0.1, 0.96)
    fig.tight_layout()
    fig.savefig(OUTDIR / "t2_gas_bartz.png", dpi=150)
    plt.close(fig)


def print_summary(res):
    for t, r in res["runs"].items():
        s = r["summary"]
        print(f"test {t} pt={r['pt_psia']} T0={r['Tt0_R']}R c*={r['inputs']['c_star']:.1f} "
              f"peak meas z/L={s['peak_meas']['z_over_L']} h={s['peak_meas']['h']:.0f}; "
              f"peak Bartz z/L={s['peak_bartz']['z_over_L']} h={s['peak_bartz']['h']:.0f}; p/p={s['peak_to_peak_ratio']:.3f}; "
              f"throat {s['throat_station_ratio_z0603']:.3f}")
        for k in ("convergent", "throat_region", "divergent", "all"):
            print(f"   {k:14s} {fmt_s(s[k])}")
    for k, p in res["pooled"].items():
        print("pooled", k, {kk: fmt_s(v) for kk, v in p.items()})
    print("sensitivity", json.dumps({t: {k: round(v['peak_to_peak_ratio'], 3) for k, v in s.items()}
                                     for t, s in res["sensitivity"].items()}))
    print("props", json.dumps(res["property_crosscheck"], indent=0))
    print("curveE", res["author_curve_E_check"])
    print("jax", res["jax_parity_275_throat"])
    print("applicability", res["applicability"]["geometry_state"], res["applicability"]["state"],
          res["applicability"]["inputs"])


if __name__ == "__main__":
    main()
