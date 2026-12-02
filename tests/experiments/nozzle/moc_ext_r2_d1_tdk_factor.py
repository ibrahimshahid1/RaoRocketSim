"""R2-D1 (algebra/transcription): placement of the energy-release factor in the TDK delivered-Isp relation.

Opt-in rev2 diagnostic (moc_extensions_plan_2026-11-21, work package B3). Also hosts the small result-writing helpers
shared by the moc_ext_r2_d* scripts; every output goes under rev2/opus_b_B3/, never under the rev1 opus_b/ tree.
Run: .venv-jax/bin/python -m tests.experiments.nozzle.moc_ext_r2_d1_tdk_factor
"""

from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from tests.experiments.nozzle import moc_ext_e00_common as C

R2_OUT = C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B3"
TP2725_PDF = C.REPO / "propulsion_texts/experimental_validation/19870015990.pdf"
CR178628_PDF = C.REPO / "builds/moc_extensions_plan_2026-11-21/scout1_thermo/downloads/19860007470.pdf"
REV1_G3 = C.REPO / "builds/moc_extensions_plan_2026-11-21/rev2/orchestrator/rev1_snapshot/sections/06_g3.tex"
ETAS = (0.95, 0.97, 0.98, 0.99, 1.0)
DF_OVER_F = (0.0, 0.005, 0.01, 0.02, 0.03)
G0 = 9.80665
IDENTITY_TOL = 1e-12
ADJUSTED_TOL_S = 0.02

# TP-2725 (Smith, Pavli, Kacynski 1987), transcribed from the rendered page images.
# Table II (PDF p.6, printed 4): characteristic exhaust velocity efficiency eta_c*, percent.
TABLE_II_ETA_CSTAR_PCT = {112: 96.4, 113: 95.8, 114: 95.3, 115: 94.9, 117: 97.2, 120: 95.9, 121: 96.2, 123: 97.2,
                          124: 97.8, 125: 96.5, 136: 97.4, 137: 96.0}
# Table III (PDF p.7, printed 5): predicted vacuum Isp (s) for ODE, ODK, MOC, TDK/BLM laminar, adjusted; and the
# predicted propellant flow rate (kg/s).
TABLE_III = {
    112: {"ODE": 504.8, "ODK": 498.45, "MOC": 494.211, "TDK_BLM": 482.714, "adjusted": 465.34, "eta_isp_adj_pct": 92.18,
          "mdot_kg_s": 0.5034},
    113: {"ODE": 507.4, "ODK": 498.44, "MOC": 494.622, "TDK_BLM": 481.921, "adjusted": 461.68, "eta_isp_adj_pct": 90.99,
          "mdot_kg_s": 0.5065},
    114: {"ODE": 509.2, "ODK": 496.89, "MOC": 493.59, "TDK_BLM": 479.678, "adjusted": 457.13, "eta_isp_adj_pct": 89.77,
          "mdot_kg_s": 0.5245},
    115: {"ODE": 509.5, "ODK": 494.77, "MOC": 491.734, "TDK_BLM": 476.894, "adjusted": 452.57, "eta_isp_adj_pct": 88.83,
          "mdot_kg_s": 0.5243},
    120: {"ODE": 507.8, "ODK": 499.02, "MOC": 495.126, "TDK_BLM": 482.347, "adjusted": 462.57, "eta_isp_adj_pct": 91.09,
          "mdot_kg_s": 0.5027},
    121: {"ODE": 507.0, "ODK": 499.21, "MOC": 495.287, "TDK_BLM": 483.006, "adjusted": 464.65, "eta_isp_adj_pct": 91.65,
          "mdot_kg_s": 0.5066},
    137: {"ODE": 502.0, "ODK": 494.19, "MOC": 480.215, "TDK_BLM": 470.87, "adjusted": 452.035, "eta_isp_adj_pct": 90.05,
          "mdot_kg_s": 0.5051},
}


def r2_dir(exp: str) -> Path:
    d = (R2_OUT / exp.lower()).resolve()
    if C.OUT_ROOT.resolve() in d.parents or d == C.OUT_ROOT.resolve():
        raise RuntimeError(f"refusing to write under the rev1 tree: {d}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_result(exp: str, script, t0: float, inputs: dict, result: dict, extra_scripts=()) -> dict:
    out_dir = r2_dir(exp)
    base = {
        "id": f"R2-{exp.upper()}",
        "generated_by": C.rel(script),
        "command": " ".join([C.rel(sys.executable)] + sys.orig_argv[1:]) if hasattr(sys, "orig_argv") else " ".join(
            sys.argv),
        "git_head": C.git_head(),
        "script_sha256": {C.rel(p): C.sha256(p) for p in sorted({Path(script).resolve(), Path(__file__).resolve(),
                                                                   *[Path(p).resolve() for p in extra_scripts]})},
        "lrekit_sources_sha256": C.raosim_sources(),
        "input_sha256": {C.rel(p): (h if h is not None else C.sha256(p)) for p, h in inputs.items()},
        "wall_time_s": round(time.time() - t0, 3),
    }
    base.update(result)
    out = C.jsonable(base)
    with open(out_dir / "result.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


def rev1_form(eta, isp, mdot, dF, g0=G0):
    F = mdot * g0 * isp
    return eta * isp * (1 - dF / F)


def cr178628_form(eta, isp, mdot, dF, g0=G0):
    return eta * isp - dF / (mdot * g0)


def placement_difference(eta, mdot, dF, g0=G0):
    return (1 - eta) * dF / (mdot * g0)


def exact_identity_check():
    """Exact rational check of rev1 - CR178628 - (1 - eta) dF/(mdot g0) = 0 on a tensor grid.

    The cleared expression is a polynomial of degree <= 2 in each of (eta, I', mdot, g0, dF), so vanishing on a grid of
    three distinct values per variable proves the identity."""
    vals = [Fraction(1, 3), Fraction(7, 5), Fraction(11, 2)]
    n = worst = 0
    for eta in vals:
        for isp in vals:
            for mdot in vals:
                for g0 in vals:
                    for dF in vals:
                        lhs = rev1_form(eta, isp, mdot, dF, g0) - cr178628_form(eta, isp, mdot, dF, g0)
                        rhs = placement_difference(eta, mdot, dF, g0)
                        worst = max(worst, abs(lhs - rhs))
                        n += 1
    return {"points": n, "max_abs_residual": float(worst), "exact_zero": worst == 0}


def numeric_grid(isp=TABLE_III[112]["MOC"], mdot=TABLE_III[112]["mdot_kg_s"]):
    rows = []
    worst = 0.0
    F = mdot * G0 * isp
    for eta in ETAS:
        for d in DF_OVER_F:
            dF = d * F
            a = rev1_form(eta, isp, mdot, dF)
            b = cr178628_form(eta, isp, mdot, dF)
            diff = placement_difference(eta, mdot, dF)
            rel = abs((a - b) - diff) / isp
            worst = max(worst, rel)
            rows.append({"eta": eta, "dF_over_F": d, "isp_rev1_s": a, "isp_cr178628_s": b, "difference_s": a - b,
                         "predicted_difference_s": diff, "relative_effect_on_isp": (a - b) / isp,
                         "identity_rel_residual": rel})
    return rows, worst


def tp2725_rows():
    rows = []
    for rd, t3 in TABLE_III.items():
        eta = TABLE_II_ETA_CSTAR_PCT.get(rd)
        if eta is None:
            rows.append({"reading": rd, "status": "UNAVAILABLE", "reason": "Table II eta_c* not legible"})
            continue
        e = eta / 100.0
        adj = e * t3["TDK_BLM"]
        bl_deficit = t3["MOC"] - t3["TDK_BLM"]
        cr_form = e * t3["MOC"] - bl_deficit
        rows.append({
            "reading": rd, "eta_cstar": e, "isp_moc_s": t3["MOC"], "isp_tdk_blm_s": t3["TDK_BLM"],
            "adjusted_table_s": t3["adjusted"], "adjusted_reproduced_s": adj, "abs_diff_s": abs(adj - t3["adjusted"]),
            "status": "PASS" if abs(adj - t3["adjusted"]) <= ADJUSTED_TOL_S else "FAIL",
            "eta_isp_adjusted_table_pct": t3["eta_isp_adj_pct"],
            "eta_isp_adjusted_reproduced_pct": 100.0 * t3["adjusted"] / t3["ODE"],
            "INFERENCE_bl_deficit_isp_s": bl_deficit,
            "INFERENCE_cr178628_form_s": cr_form,
            "INFERENCE_tp2725_minus_cr178628_s": adj - cr_form,
            "INFERENCE_check_(1-eta)*deficit_s": (1.0 - e) * bl_deficit,
        })
    return rows


def main():
    t0 = time.time()
    ex = exact_identity_check()
    grid, worst = numeric_grid()
    tp = tp2725_rows()
    identity_ok = ex["exact_zero"] and worst <= IDENTITY_TOL
    reproduced = [r for r in tp if r["status"] != "UNAVAILABLE"]
    tp_ok = bool(reproduced) and all(r["status"] == "PASS" for r in reproduced)
    status = "PASS" if identity_ok and tp_ok else "FAIL"
    effect = {f"eta={e}": {f"dF/F'={d}": next(r["relative_effect_on_isp"] for r in grid
                                              if r["eta"] == e and r["dF_over_F"] == d) for d in DF_OVER_F}
              for e in ETAS}
    result = {
        "status": status,
        "evidence_class": "algebra and source transcription",
        "labels": ["DIAGNOSTIC", "no code path uses either form"],
        "hypotheses": {
            "H-D1-identity": {"statement": "rev1 - CR178628 = (1 - eta) dF_BLM/(mdot' g0)",
                              "criterion": f"<= {IDENTITY_TOL} relative (to I'_sp) on the grid; exact rational check",
                              "result": "PASS" if identity_ok else "FAIL"},
            "H-D1-tp2725": {"statement": "TP-2725 'adjusted' = eta_c* x TDK/BLM for every Table III reading",
                            "criterion": f"|reproduced - table| <= {ADJUSTED_TOL_S} s per legible reading",
                            "result": "PASS" if tp_ok else "FAIL"},
        },
        "sources": {
            "cr178628": {"pdf": C.rel(CR178628_PDF), "page": "PDF p.26, printed 2-4",
                         "equation": "I_sp,deliv = eta_DER I_sp,TDK' - dF_BLM / mdot_TDK'",
                         "page_image": C.rel(R2_OUT / "pages/tdk-026.png")},
            "rev1": {"file": C.rel(REV1_G3), "line": 6,
                     "equation": "I_sp,del = eta_DER I'_sp (1 - dF_BLM/F')"},
            "tp2725": {"pdf": C.rel(TP2725_PDF),
                       "table_II": "PDF p.6, printed 4 (eta_c* column)",
                       "table_III": "PDF p.7, printed 5 (ODE, ODK, MOC, TDK/BLM laminar, adjusted columns)",
                       "text": "PDF p.7, printed 5: 'the TDK predictions were multiplied by the experimental "
                               "characteristic velocity efficiencies shown in table II'",
                       "page_images": [C.rel(R2_OUT / f"pages/{n}") for n in (
                           "tp2725-06.png", "tp2725-06-tableII-lower-06.png", "tp2725-07.png",
                           "tp2725-07-tableIII-isp-07.png")]},
        },
        "derivation": ["F' = mdot' g0 I'", "rev1 = eta I' (1 - dF/F') = eta I' - eta dF/(mdot' g0)",
                       "CR178628 = eta I' - dF/(mdot' g0)", "rev1 - CR178628 = (1 - eta) dF/(mdot' g0)",
                       "with d = dF/F': (1 - eta) d I'"],
        "metrics": {
            "exact_rational_check": ex,
            "numeric_grid": {"isp_prime_s": TABLE_III[112]["MOC"], "mdot_prime_kg_s": TABLE_III[112]["mdot_kg_s"],
                             "g0": G0, "max_identity_rel_residual": worst, "rows": grid},
            "numeric_effect_relative_to_isp": effect,
            "tp2725": {"table_II_eta_cstar_pct": TABLE_II_ETA_CSTAR_PCT, "table_III": TABLE_III, "rows": tp,
                       "max_abs_diff_s": max(r["abs_diff_s"] for r in reproduced)},
        },
        "inference_note": ("INFERENCE (not stated on the page): taking the Table III MOC column as I'_sp and MOC - "
                           "TDK/BLM as dF_BLM/(mdot' g0), the CR-178628 form is eta_c* MOC - (MOC - TDK/BLM); TP-2725 "
                           "practice (eta_c* x TDK/BLM) exceeds it by (1 - eta_c*)(MOC - TDK/BLM)."),
        "not_established": "Which convention any delivered-Isp code path should adopt; physical validity of either.",
    }
    out = write_result("r2_d1", __file__, t0, {TP2725_PDF: None, CR178628_PDF: None, REV1_G3: None}, result)
    print("R2-D1", out["status"], worst, out["metrics"]["tp2725"]["max_abs_diff_s"])
    return out


if __name__ == "__main__":
    main()
