"""T2 (coolant side) validation: Meyer 1995, NASA TM-106985, against LREKit's
unchanged coolant-side correlations.

Assessment only: no correlation constant is tuned.  Reads the transcription
``data/meyer_tm106985.json`` and writes

  builds/nasa_hotfire_validation_2026-12-05/t2_cool_results.json
  builds/nasa_hotfire_validation_2026-12-05/t2_cool_results.md
  builds/nasa_hotfire_validation_2026-12-05/t2_cool_sieder_tate.png

Run from the repository root:

    .venv-jax/bin/python tests/experiments/validation/nasa_hotfire/t2_cool_compare.py

Models under test (CODE):
  lrekit.components.cooling.screens.sieder_tate_coefficient   (Nu = 0.027 Re^0.8 Pr^(1/3) (mu_b/mu_w)^0.14)
  lrekit.components.cooling.screens.curvature_correction_factor (opt-in [Re (D_h/2R_c)^2]^(+-0.05))
  lrekit.numerics.jax.thermal.sieder_tate_hc                    (JAX twin, cross-checked)
  lrekit.components.cooling.screens.darcy_friction_factor       (not assessable: no measured dp)
  lrekit.components.cooling.screens.rectangular_duct_laminar_nusselt (not reached: Re >= 2.5e5)

Nitrogen properties: CoolProp (HEOS 'Nitrogen').  Wall conductivity for the
outside->inside wall correction: lrekit.core.materials (Inconel 718 k = 15.0;
'Stainless 316L' k = 16.3 used as the SS 304 surrogate), +-20% band.

Because the source does not publish per-run mass flow or pressure, two routes
are used (see the results JSON for every intermediate number):

  A. TS1, RDG 169 (Fig 4): absolute h.  The mass flux is reconstructed from the
     author's own plotted quantities: local q'' = h (Tw_i - Tb) with a 1-D
     cylindrical-wall correction, integrated over the central stations, divided
     by the enthalpy rise of the author's bulk-temperature profile.  The unknown
     back-pressure is swept over the three Table 3 levels.
  B. Ratio chain for everything reported as Nu_exp / Nu_modTaylor (Figs 7, 9,
     10):  pred/meas = [Nu_ST / Nu_mT] / [Nu_exp / Nu_mT].  Nu_ST/Nu_mT does not
     depend on Re (both ~Re^0.8), only on Pr, mu_b/mu_w and Tw/Tb, so it is
     computable from the plotted temperatures.  For RDG 285 the Reynolds number
     is recovered from the author's plotted Taylor step (Re (r_h/R_c)^2 = psi^20).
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

from lrekit.components.cooling.screens import (  # noqa: E402
    curvature_correction_factor,
    darcy_friction_factor,
    hydraulic_diameter,
    rectangular_duct_laminar_nusselt,
    sieder_tate_coefficient,
)
from lrekit.core.materials import get_material  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent / "data" / "meyer_tm106985.json"
OUTDIR = REPO / "builds" / "nasa_hotfire_validation_2026-12-05"
FLUID = "Nitrogen"


# --------------------------------------------------------------------------- #
def n2(T, P):
    """Bulk/wall N2 properties from CoolProp (SI)."""
    return {
        "mu": PropsSI("V", "T", T, "P", P, FLUID),
        "cp": PropsSI("C", "T", T, "P", P, FLUID),
        "k": PropsSI("L", "T", T, "P", P, FLUID),
        "h": PropsSI("H", "T", T, "P", P, FLUID),
    }


def nu_sieder_tate_lrekit(G, Dh, Tb, Tw, P):
    """Nu from LREKit's sieder_tate_coefficient (unchanged), bulk props at Tb,
    mu_wall at the inside wall temperature."""
    b, w = n2(Tb, P), n2(Tw, P)
    h = float(sieder_tate_coefficient(G, Dh, {"k": b["k"], "cp": b["cp"]},
                                      mu_bulk=b["mu"], mu_wall=w["mu"]))
    return h * Dh / b["k"], h


def nu_mod_taylor(G, Dh, Tb, Tw, P):
    """Author's straight-tube fit (Figs 6, 7, 10): 0.023 Re^0.8 Pr^0.4 (Tw/Tb)^-0.3."""
    b = n2(Tb, P)
    Re = G * Dh / b["mu"]
    Pr = b["mu"] * b["cp"] / b["k"]
    return 0.023 * Re**0.8 * Pr**0.4 * (Tw / Tb) ** -0.3


def cf_st_over_mt(Tb, Tw, P, Dh=5e-3, Re=5e5):
    """Nu_ST(LREKit)/Nu_modTaylor at the same state.  Re-independent (checked)."""
    mu_b = n2(Tb, P)["mu"]
    G = Re * mu_b / Dh
    return nu_sieder_tate_lrekit(G, Dh, Tb, Tw, P)[0] / nu_mod_taylor(G, Dh, Tb, Tw, P)


def cyl_wall_resistance(ri, ro, k):
    """dT/q''_inner for uniform generation in a tube wall, adiabatic outside."""
    qppp_per_q = 2 * ri / (ro**2 - ri**2)
    return qppp_per_q / (2 * k) * (ro**2 * np.log(ro / ri) - (ro**2 - ri**2) / 2)


def stats(r):
    r = np.asarray(r, float)
    return {"n": int(r.size), "mean": float(r.mean()), "min": float(r.min()), "max": float(r.max()),
            "mean_signed_error_pct": float(100 * (r.mean() - 1)),
            "rms_log_error_pct": float(100 * np.sqrt(np.mean(np.log(r) ** 2)))}


# --------------------------------------------------------------------------- #
def route_A_ts1(d):
    st = d["observables"]["TS1_RDG169_fig4"]
    Di = d["geometry"]["TS1"]["inside_diameter"]["si"]
    Do = d["geometry"]["TS1"]["outside_diameter"]["si"]
    k_nom = get_material("Stainless 316L").conductivity  # CODE: materials.py (SS 304 surrogate)
    x = np.array([s["x_digitized_cm"] for s in st]) * 1e-2
    Tw_o = np.array([s["Tw_outside"]["si"] for s in st])
    Tb = np.array([s["Tb"]["si"] for s in st])
    h_meas = np.array([s["h_x"]["si"] for s in st])
    central = np.array([s["region"] == "central" for s in st])
    # straight-line fit of the author's Tb over the central stations (less digitization noise)
    pfit = np.polyfit(x[central], Tb[central], 1)
    out = {"k_wall_W_mK": k_nom, "Tb_fit_K": {"intercept": pfit[1], "slope_K_per_m": pfit[0]}, "cases": []}
    for P_MPa in (2.1, 4.8, 8.3):
        for kfac in (1.0, 0.8, 1.2):
            P = P_MPa * 1e6
            Rw = cyl_wall_resistance(Di / 2, Do / 2, k_nom * kfac)
            q = h_meas * (Tw_o - Tb) / (1 + h_meas * Rw)
            Tw_i = Tw_o - q * Rw
            xc, qc = x[central], q[central]
            Q_per_len = np.pi * Di * np.trapezoid(qc, xc)  # W
            dH = n2(np.polyval(pfit, xc[-1]), P)["h"] - n2(np.polyval(pfit, xc[0]), P)["h"]
            mdot = Q_per_len / dH
            G = mdot / (np.pi * Di**2 / 4)
            rows = []
            for i in range(len(st)):
                Nu_st, h_st = nu_sieder_tate_lrekit(G, Di, Tb[i], Tw_i[i], P)
                b = n2(Tb[i], P)
                Nu_exp = h_meas[i] * Di / b["k"]
                Nu_mt = nu_mod_taylor(G, Di, Tb[i], Tw_i[i], P)
                rows.append({"x_cm": float(x[i] * 100), "region": st[i]["region"],
                             "Tb_K": float(Tb[i]), "Tw_outside_K": float(Tw_o[i]), "Tw_inside_K": float(Tw_i[i]),
                             "q_inner_MW_m2": float(q[i] / 1e6), "Re_b": float(G * Di / b["mu"]),
                             "h_meas_W_m2K": float(h_meas[i]), "h_ST_W_m2K": float(h_st),
                             "Nu_exp": float(Nu_exp), "Nu_ST": float(Nu_st), "Nu_modTaylor": float(Nu_mt),
                             "ratio_ST_over_meas": float(h_st / h_meas[i]),
                             "reconstructed_Nu_exp_over_modTaylor": float(Nu_exp / Nu_mt)})
            out["cases"].append({"P_MPa": P_MPa, "k_wall_factor": kfac, "mdot_kg_s": float(mdot),
                                 "G_kg_m2s": float(G), "q_avg_central_MW_m2": float(qc.mean() / 1e6),
                                 "stations": rows,
                                 "central_ratio_stats": stats([r["ratio_ST_over_meas"] for r in rows
                                                               if r["region"] == "central"]),
                                 "central_reconstructed_fig7_ratio": stats(
                                     [r["reconstructed_Nu_exp_over_modTaylor"] for r in rows if r["region"] == "central"])})
    return out


def route_B_fig7(d, ts1A):
    """Pooled 20-test Fig 7 ratios -> Sieder-Tate pred/meas through the conversion band."""
    grid = []
    for P in (2.1e6, 4.8e6, 8.3e6):
        for Tb in (280.0, 320.0, 360.0):
            for twtb in (1.05, 1.25, 1.5, 1.75, 2.0):
                grid.append(cf_st_over_mt(Tb, Tb * twtb, P))
    cf_lo, cf_hi = min(grid), max(grid)
    # RDG 169-specific conversion (central stations, P = 4.8 MPa case)
    case = next(c for c in ts1A["cases"] if c["P_MPa"] == 4.8 and c["k_wall_factor"] == 1.0)
    cf169 = [r["Nu_ST"] / r["Nu_modTaylor"] for r in case["stations"] if r["region"] == "central"]
    rows = []
    for s in d["observables"]["TS1_all20_fig7_ratio_to_modified_Taylor"]:
        lo, hi = s["ratio_min"]["si"], s["ratio_max"]["si"]
        rows.append({"x_cm": s["x_cm"], "region": s["region"], "fig7_min": lo, "fig7_max": hi,
                     "pred_over_meas_min": cf_lo / hi, "pred_over_meas_max": cf_hi / lo,
                     "pred_over_meas_at_RDG169_CF": float(np.mean(cf169)) / (0.5 * (lo + hi))})
    return {"CF_ST_over_modTaylor_band": [cf_lo, cf_hi],
            "CF_band_domain": "P in {2.1,4.8,8.3} MPa, Tb in {280,320,360} K, Tw/Tb in [1.05, 2.0] (Table 3)",
            "CF_RDG169_central_mean": float(np.mean(cf169)),
            "stations": rows}


def route_C_ts5(d):
    g = d["geometry"]["TS5"]
    w, hgt = g["inside_dimensions"]["si"]
    Dh = hydraulic_diameter(w, hgt)                     # CODE screens.py:429
    A = w * hgt
    perim = 2 * (w + hgt)
    Rc = g["bend_mean_radius"]["si"]
    t_short = (g["outside_dimensions"]["si"][1] - hgt) / 2
    k_nom = get_material("Inconel 718").conductivity   # CODE materials.py
    f10 = d["observables"]["TS5_RDG285_fig10_curvature_factor"]
    f8 = d["observables"]["TS5_RDG285_fig8"]
    a, b = f8["bulk_line_Tb_plus_325"]["a_K"] - 325.0, f8["bulk_line_Tb_plus_325"]["b_K_per_cm"]
    Tb_of = lambda xcm: a + b * xcm  # noqa: E731
    tay = f10["taylor_step"]
    arg = 0.5 * (tay["concave_level"]["si"] ** 20 + tay["convex_level"]["si"] ** -20)
    Re_author = arg * d["geometry"]["TS5"]["Rc_over_Rh"]["si"] ** 2
    ext = {"concave": tay["concave_extent"]["si"], "convex": tay["convex_extent"]["si"]}
    tw8 = {"concave": f8["concave_Tw_outside"], "convex": f8["convex_Tw_outside"]}
    x_mid = 0.5 * (ext["concave"][0] + ext["concave"][1])
    cases = []
    for P_MPa in (2.1, 4.5, 6.9):
        P = P_MPa * 1e6
        G = Re_author * n2(Tb_of(x_mid), P)["mu"] / Dh
        dH = n2(Tb_of(24.23), P)["h"] - n2(Tb_of(0.81), P)["h"]
        q_avg = G * A * dH / ((24.23 - 0.81) * 1e-2) / perim
        dT_nom = q_avg * t_short / (2 * k_nom)
        for dT_fac in (1.0, 0.0, 2.0):
            dTw = dT_nom * dT_fac
            rows = []
            for wall in ("concave", "convex"):
                sign = 1.0 if wall == "concave" else -1.0
                for p in f10[wall]:
                    xcm, psi = p["x"]["si"], p["psi_c"]["si"]
                    cand = [(abs(t["x_cm"] - xcm), t["T"]["si"]) for t in tw8[wall]]
                    dx, Two = min(cand)
                    tw_note = "fig8"
                    if dx > 0.5:  # convex 21.69 cm: no Fig 8 temperature
                        Two, tw_note = 680.0, "assumed 680 K (no Fig 8 point; INFERENCE)"
                    Tb = Tb_of(xcm)
                    Twi = Two - dTw
                    mu_b = n2(Tb, P)["mu"]
                    Re_loc = G * Dh / mu_b
                    Nu_st, h_st = nu_sieder_tate_lrekit(G, Dh, Tb, Twi, P)
                    Nu_mt = nu_mod_taylor(G, Dh, Tb, Twi, P)
                    in_bend = ext[wall][0] <= xcm <= ext[wall][1]
                    C = float(curvature_correction_factor(Re_loc, Dh, sign * Rc)) if in_bend else 1.0
                    Nu_exp = psi * Nu_mt
                    region = ("bus_end_effect" if xcm < 2.0 else "in_bend" if in_bend else "pre_bend_straight")
                    rows.append({"wall": wall, "x_cm": xcm, "region": region, "psi_exp": psi,
                                 "Tb_K": Tb, "Tw_outside_K": Two, "Tw_inside_K": Twi, "Tw_source": tw_note,
                                 "Re_b": Re_loc, "Nu_exp_reconstructed": Nu_exp, "Nu_ST": Nu_st,
                                 "Nu_modTaylor": Nu_mt, "C_lrekit_curv": C,
                                 "ratio_ST_straight": Nu_st / Nu_exp,
                                 "ratio_ST_with_lrekit_curv": Nu_st * C / Nu_exp})
            cases.append({"P_MPa": P_MPa, "wall_dT_factor": dT_fac, "wall_dT_K": dTw,
                          "G_kg_m2s": G, "q_avg_MW_m2": q_avg / 1e6, "rows": rows})
    return {"Dh_m": Dh, "Re_author_from_taylor_step": Re_author, "Re_arg": arg,
            "lrekit_C_concave_at_Re_author": float(curvature_correction_factor(Re_author, Dh, Rc)),
            "lrekit_C_convex_at_Re_author": float(curvature_correction_factor(Re_author, Dh, -Rc)),
            "aspect_ratio_alpha": w / hgt, "cases": cases}


def route_D_fig9(d, c5):
    """Fig 9 (5 tests, concave, Nu_exp/(Nu_mT * Taylor)): Taylor's factor equals LREKit's
    curvature_correction_factor, so pred/meas(ST*C) = CF / fig9 ratio."""
    base = next(c for c in c5["cases"] if c["P_MPa"] == 4.5 and c["wall_dT_factor"] == 1.0)
    cf_conc = {round(r["x_cm"], 1): r["Nu_ST"] / r["Nu_modTaylor"] for r in base["rows"] if r["wall"] == "concave"}
    allcf = [r["Nu_ST"] / r["Nu_modTaylor"] for c in c5["cases"] for r in c["rows"]]
    rows = []
    for s in d["observables"]["TS5_fig9_concave_ratio_to_modTaylor_times_Taylor_factor"]:
        xk = min(cf_conc, key=lambda k: abs(k - s["x_cm"]))
        lo, hi = s["ratio_min"]["si"], s["ratio_max"]["si"]
        rows.append({"x_cm": s["x_cm"], "region": s["region"], "fig9_min": lo, "fig9_max": hi,
                     "CF_RDG285": cf_conc[xk],
                     "pred_over_meas_min": cf_conc[xk] / hi, "pred_over_meas_max": cf_conc[xk] / lo,
                     "factor_applied_by_author": s["region"] == "in_bend"})
    return {"CF_band_RDG285_all_cases": [min(allcf), max(allcf)], "stations": rows}


def jax_twin_check():
    try:
        from lrekit.numerics.jax.thermal import sieder_tate_hc
    except Exception as exc:  # pragma: no cover
        return {"status": f"not run: {exc}"}
    b, w = n2(320.0, 4.8e6), n2(420.0, 4.8e6)
    G, Dh = 4000.0, 5.64e-3
    h_np = float(sieder_tate_coefficient(G, Dh, {"k": b["k"], "cp": b["cp"]}, mu_bulk=b["mu"], mu_wall=w["mu"]))
    h_jx = float(sieder_tate_hc(G, Dh, k=b["k"], cp=b["cp"], mu_bulk=b["mu"], mu_wall=w["mu"]))
    return {"h_numpy": h_np, "h_jax": h_jx, "rel_diff": abs(h_np - h_jx) / h_np}


# --------------------------------------------------------------------------- #
def figure(ts1A, c5, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#bdbdbd", "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.0), constrained_layout=True)

    # (a) TS1 RDG169
    ax = axs[0]
    cases = {c["P_MPa"]: c for c in ts1A["cases"] if c["k_wall_factor"] == 1.0}
    xs = np.array([r["x_cm"] for r in cases[4.8]["stations"]])
    nu_meas = np.array([r["Nu_exp"] for r in cases[4.8]["stations"]])
    lo = np.min([[r["Nu_ST"] for r in c["stations"]] for c in cases.values()], axis=0)
    hi = np.max([[r["Nu_ST"] for r in c["stations"]] for c in cases.values()], axis=0)
    mid = np.array([r["Nu_ST"] for r in cases[4.8]["stations"]])
    ax.axvspan(0, 5.0, color="#f0f0f0", lw=0); ax.axvspan(36.5, 43.2, color="#f0f0f0", lw=0)
    ax.fill_between(xs, lo, hi, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(xs, mid, "s", color=ORANGE, ms=6, mec="white", mew=1, label="LREKit Sieder-Tate, straight")
    ax.plot(xs, nu_meas, "o", color=BLUE, ms=6, mec="white", mew=1, label="Measured (author h, Fig 4)")
    ax.set_title("TS1 circular tube, RDG 169 (straight)", loc="left", color=INK)
    ax.set_xlabel("Heated length x, cm"); ax.set_ylabel("Nu (bulk properties)")
    ax.set_xlim(0, 43.5); ax.set_ylim(0, None)
    ax.text(0.3, 0.04, "bus end\neffects", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.5)
    ax.text(37.0, 0.04, "bus end\neffects", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)

    # (b), (c) TS5 RDG285 concave / convex
    base = next(c for c in c5["cases"] if c["P_MPa"] == 4.5 and c["wall_dT_factor"] == 1.0)
    for ax, wall in zip(axs[1:], ("concave", "convex")):
        rows = [r for r in base["rows"] if r["wall"] == wall]
        allr = [[r for r in c["rows"] if r["wall"] == wall] for c in c5["cases"]]
        x = np.array([r["x_cm"] for r in rows])
        meas = np.array([r["Nu_exp_reconstructed"] for r in rows])
        st = np.array([r["Nu_ST"] for r in rows])
        stc = np.array([r["Nu_ST"] * r["C_lrekit_curv"] for r in rows])
        stlo = np.min([[r["Nu_ST"] for r in rr] for rr in allr], axis=0)
        sthi = np.max([[r["Nu_ST"] for r in rr] for rr in allr], axis=0)
        mlo = np.min([[r["Nu_exp_reconstructed"] for r in rr] for rr in allr], axis=0)
        mhi = np.max([[r["Nu_exp_reconstructed"] for r in rr] for rr in allr], axis=0)
        e = d_ext[wall]
        ax.axvspan(e[0], e[1], color="#eaf2fc", lw=0)
        ax.text(0.5 * (e[0] + e[1]), 0.04, "45 deg bend (R_c = 13.7 cm)", transform=ax.get_xaxis_transform(),
                ha="center", color=INK2, fontsize=7.5)
        ax.errorbar(x, st, yerr=[st - stlo, sthi - st], fmt="none", ecolor=ORANGE, elinewidth=1, alpha=0.6)
        ax.plot(x, st, "s", color=ORANGE, ms=6, mec="white", mew=1, label="LREKit Sieder-Tate, straight")
        bend = np.array([r["C_lrekit_curv"] != 1.0 for r in rows])
        ax.plot(x[bend], stc[bend], "D", color=AQUA, ms=6, mec="white", mew=1,
                label="Sieder-Tate x opt-in curvature factor")
        ax.errorbar(x, meas, yerr=[meas - mlo, mhi - meas], fmt="o", color=BLUE, ms=6, mec="white", mew=1,
                    elinewidth=1, capsize=0, label="Measured (author psi_c, Figs 8 and 10)")
        ax.set_title(f"TS5 AR-10 channel, RDG 285, {wall} wall", loc="left", color=INK)
        ax.set_xlabel("Heated length x, cm")
        ax.set_xlim(0, 25.4); ax.set_ylim(0, None)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
    axs[1].set_ylabel("Nu (bulk properties)")
    fig.suptitle("Meyer 1995 (NASA TM-106985) GN2 heated tubes vs LREKit coolant-side Sieder-Tate "
                 "(measured = author-reduced h or Nu; bars/shade = unknown back-pressure and wall-correction band)",
                 color=INK, fontsize=10)
    fig.savefig(path, dpi=150)


d_ext = {}


def main():
    d = json.loads(DATA.read_text())
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tay = d["observables"]["TS5_RDG285_fig10_curvature_factor"]["taylor_step"]
    d_ext.update(concave=tay["concave_extent"]["si"], convex=tay["convex_extent"]["si"])

    ts1A = route_A_ts1(d)
    f7 = route_B_fig7(d, ts1A)
    c5 = route_C_ts5(d)
    f9 = route_D_fig9(d, c5)

    # Re-independence of the conversion factor (sanity)
    cf_re = [cf_st_over_mt(320.0, 420.0, 4.8e6, Re=r) for r in (2e5, 6e5, 1.5e6)]

    # Summary groups (ratio = pred/meas, signed: >1 over-prediction)
    A48 = next(c for c in ts1A["cases"] if c["P_MPa"] == 4.8 and c["k_wall_factor"] == 1.0)
    A_all = [c["central_ratio_stats"]["mean"] for c in ts1A["cases"]]
    base5 = next(c for c in c5["cases"] if c["P_MPa"] == 4.5 and c["wall_dT_factor"] == 1.0)

    def grp(key, wall, region):
        vals = [[r[key] for r in c["rows"] if r["wall"] == wall and r["region"] == region] for c in c5["cases"]]
        nominal = [r[key] for r in base5["rows"] if r["wall"] == wall and r["region"] == region]
        flat = [v for vv in vals for v in vv]
        if not nominal:
            return None
        return {"nominal": stats(nominal), "band_min": min(flat), "band_max": max(flat),
                "x_cm": [r["x_cm"] for r in base5["rows"] if r["wall"] == wall and r["region"] == region]}

    summary = {
        "TS1_circular_RDG169_central_ST_straight": {"nominal_P4.8": A48["central_ratio_stats"],
                                                    "mean_band_over_P_and_k": [min(A_all), max(A_all)]},
        "TS1_circular_fig7_pooled_central_ST": {
            "pred_over_meas_range": [min(r["pred_over_meas_min"] for r in f7["stations"] if r["region"] == "central"),
                                     max(r["pred_over_meas_max"] for r in f7["stations"] if r["region"] == "central")],
            "at_RDG169_CF": [r["pred_over_meas_at_RDG169_CF"] for r in f7["stations"] if r["region"] == "central"]},
        "TS5_AR10": {
            wall: {region: {"ST_straight": grp("ratio_ST_straight", wall, region),
                            "ST_with_lrekit_curv": grp("ratio_ST_with_lrekit_curv", wall, region)}
                   for region in ("bus_end_effect", "pre_bend_straight", "in_bend")}
            for wall in ("concave", "convex")},
    }
    # Bend effect isolated from the straight-correlation bias: psi in bend / psi straight (same wall)
    bi = {}
    for wall in ("concave", "convex"):
        pre = [r["psi_exp"] for r in base5["rows"] if r["wall"] == wall and r["region"] == "pre_bend_straight"]
        inb = [r for r in base5["rows"] if r["wall"] == wall and r["region"] == "in_bend"]
        bi[wall] = {"pre_bend_psi": pre, "in_bend_psi": [r["psi_exp"] for r in inb],
                    "measured_effect": float(np.mean([r["psi_exp"] for r in inb]) / np.mean(pre)),
                    "lrekit_C": float(np.mean([r["C_lrekit_curv"] for r in inb]))}
    straight = [r for r in base5["rows"] if r["region"] == "pre_bend_straight"]
    bi["AR10_straight_psi"] = [r["psi_exp"] for r in straight]
    bi["AR10_straight_psi_mean"] = float(np.mean(bi["AR10_straight_psi"]))
    bi["CF_RDG285_straight_mean"] = float(np.mean([r["Nu_ST"] / r["Nu_modTaylor"] for r in straight]))
    summary["bend_isolation"] = bi
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
    except Exception:
        rev = None
    import CoolProp
    results = {
        "source": d["header"]["source_id"], "source_sha256": d["header"]["sha256"],
        "transcription": str(DATA.relative_to(REPO)), "git_head": rev, "coolprop": CoolProp.__version__,
        "ratio_convention": "pred/meas (>1 = LREKit over-predicts the coolant-side h/Nu)",
        "models": {
            "sieder_tate_coefficient": "src/lrekit/components/cooling/screens.py:466",
            "curvature_correction_factor": "src/lrekit/components/cooling/screens.py:524",
            "darcy_friction_factor": "src/lrekit/components/cooling/screens.py:549 (not assessed: no measured dp)",
            "rectangular_duct_laminar_nusselt": "src/lrekit/components/cooling/screens.py:436 (not reached: Re>=2.5e5; "
                                                f"value at alpha=0.1 would be {rectangular_duct_laminar_nusselt(0.1):.3f})",
            "sieder_tate_hc_jax": "src/lrekit/numerics/jax/thermal.py:69",
        },
        "jax_twin_check": jax_twin_check(),
        "CF_Re_independence": cf_re,
        "darcy_note": {"measured_dp": None,
                       "blasius_vs_petukhov_at_Re_6e5": float(darcy_friction_factor(6e5)) /
                       (0.790 * np.log(6e5) - 1.64) ** -2},
        "summary": summary,
        "route_A_TS1_RDG169": ts1A, "route_B_TS1_fig7": f7, "route_C_TS5_RDG285": c5, "route_D_TS5_fig9": f9,
    }
    (OUTDIR / "t2_cool_results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    figure(ts1A, c5, OUTDIR / "t2_cool_sieder_tate.png")
    write_md(results)
    print(json.dumps(summary, indent=1, default=float))


def write_md(R):
    s = R["summary"]
    A = s["TS1_circular_RDG169_central_ST_straight"]
    B = s["TS1_circular_fig7_pooled_central_ST"]
    c5 = R["route_C_TS5_RDG285"]
    base = next(c for c in c5["cases"] if c["P_MPa"] == 4.5 and c["wall_dT_factor"] == 1.0)
    L = []
    L.append("# T2 coolant side: Meyer 1995 (NASA TM-106985) vs LREKit Sieder-Tate\n")
    L.append(f"Source sha256 {R['source_sha256'][:12]}..., transcription `{R['transcription']}` "
             f"(agent-reviewed, not owner-reviewed). Generated by "
             "`.venv-jax/bin/python tests/experiments/validation/nasa_hotfire/t2_cool_compare.py` "
             f"at git {R['git_head']}; CoolProp {R['coolprop']}. Ratios are pred/meas (>1 = LREKit over-predicts).\n")
    L.append("Measured h/Nu are the author's reductions (1-D wall conduction, computed bulk T). No per-run flow "
             "or pressure is published; RDG 169 mass flux is reconstructed from the plotted q'' and bulk-T rise, "
             "RDG 285 Re from the plotted Taylor step. Bands sweep the three Table 3 pressures and the wall "
             "correction. No measured pressure drop exists, so `darcy_friction_factor` is not assessed.\n")
    L.append("| Group | Stations | LREKit model | pred/meas nominal (mean, min-max) | band |")
    L.append("|---|---|---|---|---|")
    st = A["nominal_P4.8"]
    L.append(f"| TS1 circular, RDG 169, central (5-36 cm) | {st['n']} | Sieder-Tate | "
             f"{st['mean']:.3f} ({st['min']:.3f}-{st['max']:.3f}) | mean {A['mean_band_over_P_and_k'][0]:.3f}-"
             f"{A['mean_band_over_P_and_k'][1]:.3f} |")
    L.append(f"| TS1 circular, 20 tests (Fig 7), central | 7 | Sieder-Tate | at RDG169 CF: "
             f"{np.mean(B['at_RDG169_CF']):.3f} ({min(B['at_RDG169_CF']):.3f}-{max(B['at_RDG169_CF']):.3f}) | "
             f"{B['pred_over_meas_range'][0]:.3f}-{B['pred_over_meas_range'][1]:.3f} |")
    for wall in ("concave", "convex"):
        for region, lab in (("pre_bend_straight", "before bend"), ("in_bend", "in bend")):
            keys = (("ST_straight", "Sieder-Tate (straight)"),)
            if region == "in_bend":
                keys += (("ST_with_lrekit_curv", "ST x opt-in curvature"),)
            for key, mlab in keys:
                g = s["TS5_AR10"][wall][region][key]
                if g is None:
                    continue
                n = g["nominal"]
                xs = ", ".join(f"{x:.1f}" for x in g["x_cm"])
                L.append(f"| TS5 AR-10, RDG 285, {wall}, {lab} | {n['n']} (x = {xs} cm) | {mlab} | "
                         f"{n['mean']:.3f} ({n['min']:.3f}-{n['max']:.3f}) | {g['band_min']:.3f}-{g['band_max']:.3f} |")
    L.append("")
    L.append("Per-station TS5 (P = 4.5 MPa, nominal wall correction):\n")
    L.append("| wall | x cm | psi_c meas | Tb K | Tw_in K | Nu_meas | Nu_ST | ST/meas | C_lrekit | ST*C/meas |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in base["rows"]:
        L.append(f"| {r['wall']} | {r['x_cm']:.2f} | {r['psi_exp']:.3f} | {r['Tb_K']:.0f} | {r['Tw_inside_K']:.0f} | "
                 f"{r['Nu_exp_reconstructed']:.0f} | {r['Nu_ST']:.0f} | {r['ratio_ST_straight']:.3f} | "
                 f"{r['C_lrekit_curv']:.3f} | {r['ratio_ST_with_lrekit_curv']:.3f} |")
    L.append("")
    L.append(f"RDG 285: Re from Taylor step = {c5['Re_author_from_taylor_step']:.3g}; LREKit curvature factor "
             f"C = {c5['lrekit_C_concave_at_Re_author']:.3f} (concave) / {c5['lrekit_C_convex_at_Re_author']:.3f} "
             "(convex), a step over the arc. Bend exit lies in bus end effects: no post-bend stations exist.\n")
    bi = s["bend_isolation"]
    L.append("## What a straight-tube correlation misses (signed, model-independent)\n")
    L.append("Bend effect = mean psi_c in bend / mean psi_c on the straight stations before it (same wall, RDG 285); "
             "the ratio cancels the straight-tube correlation's own bias.\n")
    L.append("| wall | measured bend effect | LREKit opt-in factor C | straight ST misses (meas effect) | ST x C error vs meas effect |")
    L.append("|---|---|---|---|---|")
    for wall in ("concave", "convex"):
        b = bi[wall]
        L.append(f"| {wall} | {b['measured_effect']:.3f} (stations {b['in_bend_psi']}) | {b['lrekit_C']:.3f} | "
                 f"{100 * (b['measured_effect'] - 1):+.1f}% not modelled | "
                 f"{100 * (b['lrekit_C'] / b['measured_effect'] - 1):+.1f}% |")
    L.append("")
    L.append(f"Aspect-ratio effect (D_h-based): TS5 straight-station psi_c (vs the TS1-fitted modified Taylor) = "
             f"{bi['AR10_straight_psi_mean']:.3f} (stations {bi['AR10_straight_psi']}) vs TS1 central Fig 7 range "
             "0.96-1.10: no AR-10 penalty resolvable beyond +-6% (author notes 1-D reduction biases TS5 h slightly high).\n")
    L.append(f"Sieder-Tate vs the author's gas fit, same state: Nu_ST/Nu_modTaylor = {R['route_B_TS1_fig7']['CF_RDG169_central_mean']:.3f} "
             f"(RDG 169) and {bi['CF_RDG285_straight_mean']:.3f} (RDG 285 straight stations); "
             "0.027/0.023 = 1.174 of it is the leading coefficient, the rest is (mu_b/mu_w)^0.14 under-correcting "
             "the gas wall-temperature effect relative to (Tw/Tb)^-0.3 at Tw/Tb = 1.3-2.\n")
    L.append("Fig 9 (five tests, concave, author applied Taylor = LREKit factor from 13.7 cm on): "
             + "; ".join(f"x={r['x_cm']:.1f} cm ST*C/meas {r['pred_over_meas_min']:.2f}-{r['pred_over_meas_max']:.2f}"
                         for r in R["route_D_TS5_fig9"]["stations"]) + ".\n")
    L.append("Figure: `t2_cool_sieder_tate.png`. Full numbers: `t2_cool_results.json`.")
    (OUTDIR / "t2_cool_results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
