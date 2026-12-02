"""R2-D3 (numerical verification): Kliegel-Levine geometric-throat C_D and start-line binding (K0 rule).

Opt-in rev2 diagnostic (work package B3). Throat-plane integral of the local KL series copy in moc_ext_e09_kl_variants
(axi_coeffs, series_uv; coefficients untouched) against Kliegel-Levine Eqs. 13-14 (kliegel1969.pdf PDF p.3, printed
1377), and start-line C_D from the stored rev1 E09b lines (read-only).
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d3_kl_throat_cd
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from tests.experiments.nozzle import moc_ext_e00_common as C
from tests.experiments.nozzle.moc_ext_r2_d1_tdk_factor import r2_dir, write_result

CASES = ((1.23, 1.5), (1.2, 1.5), (1.4, 1.5), (1.23, 1.0), (1.23, 2.0), (1.4, 0.625))
NODES = (16, 32, 64)
QUAD_TOL = 1e-12
REPRO_TOL = 1e-12
START_VARIANTS = ("V0", "V1", "V2", "V3")
START_N = (24, 48, 64)
START_GAMMA, START_R = 1.23, 1.5
E09B = C.OUT_ROOT / "e09b"
E09C = C.OUT_ROOT / "e09c"
KL_PDF = C.REPO / "propulsion_texts/kliegel1969.pdf"


def eq13(g, R):
    return 1.0 - (g + 1.0) / R ** 2 * (1.0 / 96.0 - (8 * g + 21) / (2304.0 * R)
                                       + (754 * g * g + 2123 * g + 2553) / (276480.0 * R * R))


def eq14(g, R):
    s = 1.0 + R
    return 1.0 - (g + 1.0) / s ** 2 * (1.0 / 96.0 - (8 * g - 27) / (2304.0 * s)
                                       + (754 * g * g - 757 * g + 3633) / (276480.0 * s * s))


def t3(g, R):
    """Last retained term of Eq. 14 (its contribution to C_D is -T3)."""
    return (g + 1.0) * (754 * g * g - 757 * g + 3633) / (276480.0 * (1.0 + R) ** 4)


def throat_cd(g, R, n, sign=+1.0):
    """2 int_0^1 U [((g+1) - (g-1)(U^2+V^2))/2]^(1/(g-1)) y dy at z = 0, Gauss-Legendre with n nodes on [0, 1]."""
    from tests.experiments.nozzle.moc_ext_e09_kl_variants import series_uv
    t, w = np.polynomial.legendre.leggauss(n)
    y = 0.5 * (t + 1.0)
    w = 0.5 * w
    U, V = series_uv(y, 0.0, g, R, sign)
    rho = (0.5 * ((g + 1.0) - (g - 1.0) * (U * U + V * V))) ** (1.0 / (g - 1.0))
    return float(2.0 * np.sum(w * U * rho * y))


def signed_abs_flux(pts, gamma):
    """Start-line mass flux as nasa.calc_massflow_along_rrc (absolute) and without the absolute values (signed)."""
    from lrekit.components.nozzle.solvers.nasa import MOCNode
    wf = [MOCNode.from_char_point(p, gamma) for p in reversed(pts)]
    s = a = 0.0
    for i in range(len(wf) - 2, -1, -1):
        lo, up = wf[i + 1], wf[i]
        dr = up.r - lo.r
        if dr > 1e-15:
            dxdr = (lo.x - up.x) / dr
            rho_u = 0.5 * (up.rho * up.u + lo.rho * lo.u + dxdr * (up.rho * up.v + lo.rho * lo.v))
            da = math.pi * (up.r * up.r - lo.r * lo.r)
            s += rho_u * da
            a += abs(rho_u) * da
        else:
            q = 0.5 * math.pi * (up.r + lo.r) * ((up.rho * up.u + lo.rho * lo.u) * dr
                                                 + (up.rho * up.v + lo.rho * lo.v) * (lo.x - up.x))
            s += q
            a += abs(q)
    mdot_1d = math.pi * (2.0 / (gamma + 1.0)) ** (1.0 / (gamma - 1.0)) * math.sqrt(gamma * 2.0 / (gamma + 1.0))
    return s / mdot_1d, a / mdot_1d


def stored_line(npz, key, gamma):
    from lrekit.core.gas_dynamics import mach_angle, prandtl_meyer
    from lrekit.components.nozzle.solvers.moc import CharPoint
    pts = []
    for x, r, M, th in zip(npz[f"{key}_x"], npz[f"{key}_r"], npz[f"{key}_M"], npz[f"{key}_theta"]):
        nu, mu = prandtl_meyer(float(M), gamma), mach_angle(float(M))
        pts.append(CharPoint(x=float(x), r=float(r), theta=float(th), M=float(M), nu=nu, mu=mu,
                             compat_plus=float(th) + nu, compat_minus=float(th) - nu))
    return pts


def binding_decision(cd64, cd48, cd_throat, tt):
    """Pre-registered K0 binding (b): PASS iff |C_D,start(64) - C_D,throat| <= |T3| + 3|C_D,start(64) - C_D,start(48)|
    and C_D,start(64) <= 1."""
    n_term = 3.0 * abs(cd64 - cd48)
    bound = abs(tt) + n_term
    within = abs(cd64 - cd_throat) <= bound
    le1 = cd64 <= 1.0
    return {"cd_start_64_minus_cd_throat": cd64 - cd_throat, "bound": bound, "n_term": n_term,
            "within_bound": within, "C_D_le_1": le1, "binding": "PASS" if (within and le1) else "FAIL"}


def throat_table():
    rows = []
    for g, R in CASES:
        cd = {n: throat_cd(g, R, n) for n in NODES}
        cd_neg = throat_cd(g, R, 64, sign=-1.0)
        e13, e14, tt = eq13(g, R), eq14(g, R), t3(g, R)
        conv = abs(cd[64] - cd[32])
        rows.append({"gamma": g, "R_over_rt": R, "cd_series": {str(n): v for n, v in cd.items()},
                     "cd_series_sign_negated_64": cd_neg, "eq13": e13, "eq14": e14, "T3": tt,
                     "eq13_minus_eq14": e13 - e14, "series64_minus_eq14": cd[64] - e14,
                     "quad_32_64_abs_diff": conv, "quad_converged": conv <= QUAD_TOL,
                     "criterion_a": abs(cd[64] - e14) <= abs(tt),
                     "status": "PASS" if (abs(cd[64] - e14) <= abs(tt) and conv <= QUAD_TOL) else "FAIL"})
    return rows


def start_line_table(cd_throat, tt):
    from tests.experiments.nozzle.moc_ext_e09b_startline_review import discharge
    npz = np.load(E09B / "e09b_lines.npz")
    rec = json.load(open(E09B / "result.json"))["metrics"]["cases"]
    out, flux = {}, []
    for v in START_VARIANTS:
        cds = {}
        for n in START_N:
            key = f"{v}_n{n}"
            pts = stored_line(npz, key, START_GAMMA)
            cd = discharge(pts, START_GAMMA)
            s, a = signed_abs_flux(pts, START_GAMMA)
            cds[n] = {"C_D": cd, "e09b_recorded": rec[key]["C_D"], "repro_abs_diff": abs(cd - rec[key]["C_D"]),
                      "reproduced": abs(cd - rec[key]["C_D"]) <= REPRO_TOL, "signed": s, "absolute_local": a,
                      "signed_minus_absolute": s - a, "absolute_local_minus_discharge": a - cd}
            flux.append(s == a)
        out[v] = {"levels": {str(n): x for n, x in cds.items()}}
        out[v].update(binding_decision(cds[64]["C_D"], cds[48]["C_D"], cd_throat, tt))
    return out, all(flux)


def main():
    t0 = time.time()
    rows = throat_table()
    base = next(r for r in rows if r["gamma"] == START_GAMMA and r["R_over_rt"] == START_R)
    cd_throat = base["cd_series"]["64"]
    starts, signed_equal = start_line_table(cd_throat, base["T3"])
    e09c = json.load(open(E09C / "result.json"))["metrics"]
    closure = {v: {"mdot_exit_rel_to_start": e09c["mdot_exit_rel_to_start"][v], "C_D": e09c[v]["C_D"]}
               for v in ("V0", "V3")}
    a_ok = all(r["status"] == "PASS" for r in rows)
    repro_ok = all(x["reproduced"] for v in starts.values() for x in v["levels"].values())
    expected = {"V0": "FAIL", "V1": "FAIL", "V2": "FAIL", "V3": "PASS"}
    status = "PASS" if (a_ok and repro_ok) else "FAIL"
    result = {
        "status": status,
        "evidence_class": "numerical verification (series quadrature against the printed closed forms; stored "
                          "start lines); not benchmark agreement or validation",
        "labels": ["DIAGNOSTIC", "KL coefficients untouched (local E09 copy, sign irrelevant at z = 0)"],
        "hypotheses": {
            "a_throat_series_vs_eq14": {"criterion": "|C_D,throat(series, 64) - Eq.14| <= |T3| and |C(64) - C(32)| "
                                                     f"<= {QUAD_TOL}, each (gamma, R)",
                                        "result": "PASS" if a_ok else "FAIL",
                                        "per_case": {f"g{r['gamma']}_R{r['R_over_rt']}": r["status"] for r in rows}},
            "b_start_line_binding": {"criterion": "|C_D,start(64) - C_D,throat| <= |T3| + 3|C_D,start(64) - "
                                                  "C_D,start(48)| and C_D,start <= 1 (gamma 1.23, R 1.5)",
                                     "result": {v: starts[v]["binding"] for v in START_VARIANTS},
                                     "expected_not_criterion": expected,
                                     "matches_expectation": all(starts[v]["binding"] == expected[v] for v in expected)},
            "c_signed_equals_absolute": {"result": "PASS" if signed_equal else "DIFFERENCE REPORTED",
                                         "all_equal_exactly": signed_equal},
            "reproduce_e09b": {"criterion": f"<= {REPRO_TOL}", "result": "PASS" if repro_ok else "FAIL"},
        },
        "sources": {"kliegel_levine": {"pdf": C.rel(KL_PDF), "page": "PDF p.3, printed 1377", "equations": "13, 14",
                                       "page_images": [C.rel(C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/"
                                                              "opus_b_B3/pages/kl-3.png"),
                                                       C.rel(C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/"
                                                              "opus_b_B3/pages/kl-3-eq1314-3.png")]},
                    "k0_rule": "revision_spec.preregistered_policy.k0_cd (last-term rule is project policy)"},
        "metrics": {"throat": rows, "cd_throat_reference": {"gamma": START_GAMMA, "R": START_R, "value": cd_throat,
                                                            "T3": base["T3"], "eq14": base["eq14"]},
                    "start_lines": starts, "start_to_exit_closure_e09c": closure},
        "not_established": "Physical C_D; which start-line variant is the original KL-1969 line; the T3 rule is a "
                           "heuristic for series truncation, not an error bound.",
    }
    result["figures"] = make_figure(rows, starts, cd_throat, base["T3"])
    inputs = {E09B / "e09b_lines.npz": None, E09B / "result.json": None, E09C / "result.json": None, KL_PDF: None}
    out = write_result("r2_d3", __file__, t0, inputs, result,
                       extra_scripts=[C.REPO / "tests/experiments/nozzle/moc_ext_e09_kl_variants.py",
                                      C.REPO / "tests/experiments/nozzle/moc_ext_e09b_startline_review.py"])
    print("R2-D3", out["status"], {r["gamma"]: (r["R_over_rt"], r["series64_minus_eq14"], r["T3"]) for r in rows})
    print({v: (starts[v]["binding"], starts[v]["cd_start_64_minus_cd_throat"], starts[v]["bound"]) for v in starts})
    return out


def make_figure(rows, starts, cd_throat, tt):
    plt = C.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(C.FULL_W, 2.7))
    ax = axes[0]
    eps = np.linspace(0.2, 0.62, 60)
    R = 1.0 / eps - 1.0
    ax.plot(eps, [eq13(1.23, r) for r in R], color=C.COLORS["muted"], ls="--", lw=1.0, label="Eq. 13")
    ax.plot(eps, [eq14(1.23, r) for r in R], color=C.COLORS["ink"], lw=1.0, label="Eq. 14")
    ax.plot(eps, [throat_cd(1.23, r, 64) for r in R], color=C.COLORS["accent"], lw=1.0, ls=":",
            label="series throat integral")
    for r in rows:
        if r["gamma"] == 1.23:
            ax.plot(1.0 / (1.0 + r["R_over_rt"]), r["cd_series"]["64"], "o", ms=3, color=C.COLORS["accent"])
    ax.set_xlabel("1 / (1 + R) (–), γ = 1.23")
    ax.set_ylabel("C$_D$ (–)")
    ax.legend(loc="lower left", fontsize=6.5)
    ax = axes[1]
    col = {"V0": C.COLORS["ink"], "V1": C.COLORS["teal"], "V2": C.COLORS["accent"], "V3": C.COLORS["muted"]}
    for v, d in starts.items():
        ns = [int(n) for n in d["levels"]]
        ax.plot(ns, [d["levels"][str(n)]["C_D"] for n in ns], marker="o", ms=3, color=col[v],
                label=f"{v} ({d['binding']})")
    ax.axhline(cd_throat, color=C.COLORS["ink"], lw=0.7)
    ax.axhspan(cd_throat - abs(tt), cd_throat + abs(tt), color=C.COLORS["muted"], alpha=0.12, lw=0)
    ax.axhline(1.0, color=C.COLORS["muted"], lw=0.6, ls=":")
    ax.set_xlabel("start-line points n (–)")
    ax.set_ylabel("start-line C$_D$ (–)")
    ax.legend(loc="center right", fontsize=6.3)
    for a, letter in zip(axes, "ab"):
        a.grid(True)
        C.panel_label(a, letter)
    fig.tight_layout()
    return [C.save_figure(fig, r2_dir("r2_d3"), "r2_kl_cd_binding")]


if __name__ == "__main__":
    main()
