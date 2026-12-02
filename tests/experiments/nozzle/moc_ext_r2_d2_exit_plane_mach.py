"""R2-D2 (numerical verification, code-to-code): exit-plane versus C-D-E mass flow, C_F,vac and mass-averaged Mach.

Opt-in rev2 diagnostic (work package B3). Exit plane from the rev1 E07b exit-limited replay arrays (read-only), C-D-E
from the t19 field npz D-E arrays plus the C-D trace of the stored BVP kernel (read-only src import).
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d2_exit_plane_mach
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from tests.experiments.nozzle import moc_ext_e00_common as C
from tests.experiments.nozzle.moc_ext_r2_d1_tdk_factor import write_result

GAMMA = C.GAMMA
LEVELS = ("baseline", "refined")
E07B = C.OUT_ROOT / "e07b"
R_AXIS_TOL = 1e-6
R_EDGE_TOL = 1e-9
MDOT_TOL = 1e-3
CF_TOL = 1e-4
H_CFD10_MACH = 8.04e-4


def isentropic(M, g):
    M = np.asarray(M, float)
    T = 1.0 / (1.0 + 0.5 * (g - 1.0) * M * M)
    return T, T ** (g / (g - 1.0)), T ** (1.0 / (g - 1.0))


def exit_plane_integrals(r, M, theta, g=GAMMA, Rt=1.0):
    """Trapezoid in r on x = const: mdot (rho0 sqrt(R T0) Rt^2 units), C_F,vac (p0 pi Rt^2) and rho u_x-weighted M."""
    r, M, th = (np.asarray(a, float) for a in (r, M, theta))
    T, p, rho = isentropic(M, g)
    u = M * np.sqrt(g * T) * np.cos(th)
    w = rho * u * r
    mdot = float(2.0 * math.pi * np.trapezoid(w, r))
    cf = float(2.0 * np.trapezoid((g * M * M * np.cos(th) ** 2 * p + p) * r, r) / (Rt * Rt))
    mbar = float(np.trapezoid(M * w, r) / np.trapezoid(w, r))
    return {"mdot": mdot, "cf_vac": cf, "mbar": mbar}


def polyline_integrals(x, r, M, theta, g=GAMMA, Rt=1.0):
    """Segment-midpoint flux through a polyline (as nasa.curve_mass_flux / surface_thrust_coefficient): weight
    2 pi r rho V.n ds with n the polyline normal; signed and absolute mass flux, C_F,vac, mass-averaged M."""
    x, r, M, th = (np.asarray(a, float) for a in (x, r, M, theta))
    dx, dr = np.diff(x), np.diff(r)
    ds = np.hypot(dx, dr)
    beta = np.arctan2(dr, dx)
    Mm = np.maximum(0.5 * (M[1:] + M[:-1]), 1.000001)
    thm = 0.5 * (th[1:] + th[:-1])
    rm = np.maximum(0.5 * (r[1:] + r[:-1]), 1e-12)
    T, p, rho = isentropic(Mm, g)
    V = Mm * np.sqrt(g * T)
    vn = V * np.sin(beta - thm)
    w_signed = 2.0 * math.pi * rm * rho * vn * ds
    w_abs = np.abs(w_signed)
    ok = (np.abs(dr) > 1e-14) & (np.abs(np.sin(beta)) > 1e-14)
    mom = np.where(ok, rho * g * Mm * Mm * T * np.cos(thm) * np.sin(beta - thm) / np.where(ok, np.sin(beta), 1.0), 0.0)
    cf = float(np.sum(np.where(ok, 2.0 * math.pi * rm * (mom + p) * dr, 0.0)) / (math.pi * Rt * Rt))
    return {"mdot_abs": float(w_abs.sum()), "mdot_signed": float(w_signed.sum()), "cf_vac": cf,
            "mbar": float(np.sum(Mm * w_abs) / np.sum(w_abs)), "n_segments": int(ds.size),
            "n_reverse_flux_segments": int(np.sum(np.sign(w_signed) == -np.sign(w_signed.sum())))}


def cde_nodes(level):
    from lrekit.components.nozzle.solvers.nasa import full_control_surface_thrust
    from lrekit.components.nozzle.solvers.variational import _control_surface_flow_nodes
    sol = C.load_solution(level)
    kernel = sol.construction_diagnostics["bde_artifacts"]["kernel"]
    de_nodes = _control_surface_flow_nodes(sol.control_surface)
    fct = full_control_surface_thrust(kernel, de_nodes, gamma=GAMMA, Rt=1.0, pa_over_p0=0.0)
    cd = np.array([[p.x, p.r, p.M, p.theta] for p in fct.CD])
    de_pkl = np.array([[p.x, p.r, p.M, p.theta] for p in de_nodes])
    ref = {"cf_cde_src": fct.cf_cde, "mdot_cde_src": fct.mass_flux_cde, "cf_bvp_report": float(sol.thrust_coefficient),
           "n_cd": len(fct.CD), "complete": bool(fct.complete)}
    return cd, de_pkl, ref


def level_metrics(level):
    rep = np.load(E07B / f"replay_{level}.npz")
    fld = np.load(C.NPZ[level])
    er, eM, eth = rep["exit_r"], rep["exit_M"], rep["exit_theta"]
    de = np.column_stack([fld["ce_x_m"], fld["ce_r_m"], fld["ce_M"], fld["ce_theta_rad"]])
    cd, de_pkl, ref = cde_nodes(level)
    de_vs_pkl = float(np.max(np.abs(de - de_pkl))) if de.shape == de_pkl.shape else None
    d_join = float(np.max(np.abs(cd[-1] - de[0])))
    poly = np.vstack([cd, de[1:]])
    ex = exit_plane_integrals(er, eM, eth)
    cs = polyline_integrals(*poly.T)
    r_E = float(de[-1, 1])
    e07b = json.load(open(E07B / "result.json"))["metrics"]["levels"][level]
    sanity = {
        "exit_r_min": float(er.min()), "exit_r_max": float(er.max()), "r_E_from_ce": r_E,
        "bell_r_last": float(rep["bell_r"][-1]),
        "axis_covered": bool(er.min() <= R_AXIS_TOL), "edge_covered": bool(abs(er.max() - r_E) <= R_EDGE_TOL),
        "mdot_ratio_minus_1": ex["mdot"] / cs["mdot_abs"] - 1.0, "cf_ratio_minus_1": ex["cf_vac"] / cs["cf_vac"] - 1.0,
    }
    sanity["mdot_ok"] = abs(sanity["mdot_ratio_minus_1"]) <= MDOT_TOL
    sanity["cf_ok"] = abs(sanity["cf_ratio_minus_1"]) <= CF_TOL
    cross = {
        "exit_cf_vs_e07b_cf_forward_rel": ex["cf_vac"] / e07b["cf_forward"] - 1.0,
        "exit_mdot_vs_e07b_mdot_exit_rel": ex["mdot"] / e07b["mdot_exit"] - 1.0,
        "cde_cf_vs_src_cf_cde_rel": cs["cf_vac"] / ref["cf_cde_src"] - 1.0,
        "cde_mdot_vs_src_mass_flux_cde_rel": cs["mdot_abs"] / ref["mdot_cde_src"] - 1.0,
        "src_cf_cde_vs_bvp_report_rel": ref["cf_cde_src"] / ref["cf_bvp_report"] - 1.0,
        "ce_npz_vs_pickle_control_surface_max_abs": de_vs_pkl, "cd_end_vs_D_max_abs": d_join,
    }
    return {"exit_plane": ex | {"n_samples": int(er.size)}, "cde": cs | {"n_cd": ref["n_cd"], "n_de": int(de.shape[0])},
            "sanity": sanity, "cross_checks": cross, "src_reference": ref,
            "mbar_exit_minus_mbar_cde": ex["mbar"] - cs["mbar"]}, {"exit_r": er, "exit_M": eM, "poly": poly}


def main():
    t0 = time.time()
    inputs = {}
    for lvl in LEVELS:
        inputs[E07B / f"replay_{lvl}.npz"] = None
        inputs[C.NPZ[lvl]] = C.verify_npz(lvl)
        inputs[C.PKL[lvl]] = C.load_report()["artifact_sha256"][f"{lvl}_solution.pkl"]
    inputs[E07B / "result.json"] = None
    levels, arrays = {}, {}
    for lvl in LEVELS:
        levels[lvl], arrays[lvl] = level_metrics(lvl)
        m = levels[lvl]
        print(lvl, m["exit_plane"], m["cde"]["mdot_abs"], m["cde"]["cf_vac"], m["cde"]["mbar"], m["sanity"])
    ref = levels["refined"]["sanity"]
    sane = all(levels[l]["sanity"]["axis_covered"] and levels[l]["sanity"]["edge_covered"] for l in LEVELS) and \
        ref["mdot_ok"] and ref["cf_ok"]
    dM = {l: levels[l]["mbar_exit_minus_mbar_cde"] for l in LEVELS}
    material = abs(dM["refined"]) > H_CFD10_MACH
    status = "PASS" if sane else "INCONCLUSIVE"
    result = {
        "status": status,
        "evidence_class": "numerical verification (code-to-code); not benchmark agreement or validation",
        "labels": ["DIAGNOSTIC", "isentropic constant-gamma states (gamma 1.23)"],
        "hypotheses": {
            "sanity": {"criterion": (f"exit r from <= {R_AXIS_TOL} Rt to r_E within {R_EDGE_TOL}; refined "
                                     f"|mdot_E/mdot_CDE - 1| <= {MDOT_TOL}, |CF_E/CF_CDE - 1| <= {CF_TOL}"),
                       "result": "PASS" if sane else "FAIL (INCONCLUSIVE)"},
            "H-CFD10": {"statement": f"|Mbar_E - Mbar_CDE| > {H_CFD10_MACH} (t19 Mach band; materiality, not a gate)",
                        "value_refined": dM["refined"], "value_baseline": dM["baseline"],
                        "level_to_level_change": dM["refined"] - dM["baseline"],
                        "result": "SUPPORTED" if material else "NOT SUPPORTED"},
        },
        "configuration": {
            "exit_plane": "x = 2.94 Rt samples of the E07b exit-limited replay (opus_b/e07b/replay_<level>.npz: exit_r, "
                          "exit_M, exit_theta); trapezoid in r; mdot = 2 pi int rho u_x r dr; C_F,vac = 2 int (gamma M^2 "
                          "cos^2 theta p + p) r dr / Rt^2; Mbar weight rho u_x r",
            "cde": "C-D from full_control_surface_thrust(kernel, control-surface nodes).CD of the stored t19 solution; "
                   "D-E from the t19 field npz ce_x_m, ce_r_m, ce_M, ce_theta_rad; segment-midpoint states; weight "
                   "2 pi r rho V.n ds with n the polyline normal (absolute value; signed sum reported)",
            "normalisation": "mdot in rho0 sqrt(R T0) Rt^2 (as BoundedNet.massflow); C_F by p0 pi Rt^2",
        },
        "metrics": {"levels": levels},
        "not_established": "Which surface the CFD outlet comparator should use for Mach (both are reported); physical "
                           "validity; independence from the shared KL start line.",
    }
    figs = make_figure(arrays, levels)
    result["figures"] = figs
    out = write_result("r2_d2", __file__, t0, inputs, result)
    print("R2-D2", out["status"], dM, material)
    return out


def make_figure(arrays, levels):
    from tests.experiments.nozzle.moc_ext_r2_d1_tdk_factor import r2_dir
    plt = C.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(C.FULL_W, 2.6))
    col = {"baseline": C.COLORS["teal"], "refined": C.COLORS["accent"]}
    for lvl, a in arrays.items():
        axes[0].plot(a["exit_r"], a["exit_M"], color=col[lvl], lw=1.0, label=f"exit plane, {lvl}")
        axes[0].axhline(levels[lvl]["exit_plane"]["mbar"], color=col[lvl], lw=0.6, ls="--")
        axes[0].axhline(levels[lvl]["cde"]["mbar"], color=col[lvl], lw=0.6, ls=":")
        axes[1].plot(a["poly"][:, 0], a["poly"][:, 2], color=col[lvl], lw=1.0, label=f"C-D-E, {lvl}")
    axes[0].set_xlabel("r / R$_t$ at x = 2.94 R$_t$ (–)")
    axes[0].set_ylabel("Mach number (–)")
    axes[0].legend(loc="best", fontsize=6.5)
    axes[1].set_xlabel("x / R$_t$ along C-D-E (–)")
    axes[1].set_ylabel("Mach number (–)")
    axes[1].legend(loc="best", fontsize=6.5)
    for ax, letter in zip(axes, "ab"):
        ax.grid(True)
        C.panel_label(ax, letter)
    fig.tight_layout()
    return [C.save_figure(fig, r2_dir("r2_d2"), "r2_exit_plane_vs_cde")]


if __name__ == "__main__":
    main()
