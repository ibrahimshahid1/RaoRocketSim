#!/usr/bin/env python3
"""Offline NASA CEA chamber-state table generator (IBR-54).

Generates the packaged v2 chamber-property tables
(``src/lrekit/data/cea_tables/*_chamber_v2.npz`` + sidecar JSON + the
hash-pinned ``catalog_v2.json``) that both pipelines read at runtime.  Runtime
LREKit never imports ``cea``; only this script does.

Environment: Python >= 3.11 with ``cea==3.3.4`` (NASA CEA, Apache-2.0,
https://github.com/nasa/cea), numpy and scipy.  JAX is NOT required: the
hold-out gate evaluates the interpolant with SciPy's FITPACK interpolating
``RectBivariateSpline(kx=3, ky=3, s=0)``, which is the same not-a-knot tensor
spline the runtime ``lrekit.optimization.spline_table.TensorSpline2D`` builds
(test-pinned to 1e-12 in tests/optimization/test_spline_table.py).

Recipe per table node (decided in IBR-54 round 1; see the module docstring of
``lrekit.thermochemistry.chamber_table``):

(a) shifting-equilibrium rocket solve, ``transport=True``, full product set
    (``products_from_reactants=True``), infinite-area combustor, supersonic
    area ratios ``EPS_REF`` -> chamber Tc, M (=1/n), cp_fr, cv_fr, viscosity,
    frozen conductivity, frozen Pr, gamma_s (equilibrium), c* (equilibrium),
    vacuum Isp (equilibrium, validation only);
(b) composition frozen at the chamber, ``n_frz=1`` (RP-1311 Part II PDF p. 50:
    "Composition frozen at either combustion (Nfz=1), throat (Nfz=2), or any
    downstream point (Nfz>2)"), ``transport=False`` -> frozen c*, frozen vacuum
    Isp and exit pressure ratio (validation only).

``transport=True`` is never combined with a frozen station: CEA 3.3.4 with the
full product set then drops or garbles the exit station and reports it only as
a RuntimeWarning (reproducer: builds/ibr54/scout/t6.py).  Every solve runs with
warnings promoted to errors and must report ``converged``, ``last_error ==
SUCCESS``, the expected ``num_pts`` and finite values, or nothing is written.

Gates (any failure aborts the write):
* hold-out: >= 400 seeded random interior points, max |spline - CEA|/|CEA|
  <= 1e-4 on every field (grid refined from 13 x 17 until it passes);
* gradients: at 60 of those points, spline d/dlnPc and d/dOF against CEA
  central differences (step 1 % of a 13 x 17 cell), max error <= 3 % of the
  mean |gradient| per field and axis;
* CPG c* (gamma_fr, Ru/M, Tc) vs CEA frozen c*: <= 0.2 % at every node;
* Pr_fr vs mu*cp_fr/k_fr: <= 1e-3; M vs MW (no condensed phase): <= 1e-9;
* gamma_fr = cp_fr/cv_fr (solve a) vs gamma_s at the n_frz=1 freezing
  station (solve b): <= 2e-4; Tc(a) vs Tc(b): <= 1e-6;
* LOX/RP-1 only: SP-125 PDF p. 94 frozen example (1000 psia, O/F 2.35:
  Tc 6460 R, M 22.5, gamma 1.222, c* 5810 ft/s) reproduced within 0.5 % /
  0.5 % / 1 % / 0.5 %.

Usage (from the repository root, tools venv):
    builds/ibr54/venv-tools/bin/python scripts/generate_chamber_tables.py \
        --pairs all --out-dir src/lrekit/data/cea_tables
    builds/ibr54/venv-tools/bin/python scripts/generate_chamber_tables.py \
        --verify-cells 3 --pairs lox_rp1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lrekit.core.constants import G0_M_S2, R_UNIVERSAL_J_KMOL_K  # noqa: E402
from lrekit.thermochemistry import chamber_table as ct  # noqa: E402

CEA_REQUIRED_VERSION = "3.3.4"
EPS_REF: tuple[float, ...] = (3.0, 5.0, 8.0, 12.0, 20.0, 40.0)
GRID_SEQUENCE: tuple[tuple[int, int], ...] = ((13, 17), (17, 23), (25, 33), (33, 45))
HOLDOUT_COUNT = 400
GRADIENT_COUNT = 60
HOLDOUT_SEED = 20261214
FD_FRACTION = 0.01
#: Station-identity check on CEA's iterated exit area ratio (numerical-method
#: choice; CEA converges ae/at to ~1e-5 relative).
AREA_RATIO_RTOL = 1.0e-4
GATES = {
    "holdout_max_relative_error": 1.0e-4,
    "gradient_max_error_over_mean_abs_gradient": 0.03,
    "cpg_cstar_vs_cea_frozen_relative": 2.0e-3,
    "pr_consistency_relative": 1.0e-3,
    "condensed_phase_M_vs_MW_relative": 1.0e-9,
    "gamma_fr_vs_frozen_station_gamma_s_relative": 2.0e-4,
    "Tc_equilibrium_vs_frozen_solve_relative": 1.0e-6,
}

#: Reactant definitions: CEA thermo.inp species names and assigned
#: temperatures (each liquid's single-temperature enthalpy entry; read from
#: thermo.inp at nasa/cea commit 62ecfcc, identical species data to the 3.3.4
#: wheel).  Sources are the thermo.inp header lines.
PAIRS: dict[str, dict[str, object]] = {
    "lox_rp1": {
        "propellant": "LOX/RP-1", "oxidizer": "LOX", "fuel": "RP-1",
        "ox_species": "O2(L)", "T_ox": 90.17,
        "ox_source": "CEA thermo.inp O2(L): McBride 1996 pp85,93; h -12979 J/mol at 90.17 K",
        "fuel_species": "RP-1", "T_fuel": 298.15,
        "fuel_source": ("CEA thermo.inp RP-1: Mehta et al. AIAA 95-2962 (1995), CH1.95, "
                        "MW 13.976183, Hf -24717.7 J/mol at 298.15 K"),
        "pc_range": (1.0e6, 8.0e6), "of_range": (1.6, 3.4),
        "domain_note": ("O/F floor 1.6: below ~1.5 condensed carbon appears and the "
                        "chamber state stops being smooth in O/F (IBR-54 scout)"),
    },
    "lox_lch4": {
        "propellant": "LOX/LCH4", "oxidizer": "LOX", "fuel": "LCH4",
        "ox_species": "O2(L)", "T_ox": 90.17,
        "ox_source": "CEA thermo.inp O2(L): McBride 1996 pp85,93; h -12979 J/mol at 90.17 K",
        "fuel_species": "CH4(L)", "T_fuel": 111.643,
        "fuel_source": "CEA thermo.inp CH4(L): McBride 1996 pp85,93; h -89233 J/mol at 111.643 K",
        "pc_range": (1.0e6, 8.0e6), "of_range": (2.2, 4.4),
        "domain_note": "O/F window carried over from the v1 catalog",
    },
    "lox_lh2": {
        "propellant": "LOX/LH2", "oxidizer": "LOX", "fuel": "LH2",
        "ox_species": "O2(L)", "T_ox": 90.17,
        "ox_source": "CEA thermo.inp O2(L): McBride 1996 pp85,93; h -12979 J/mol at 90.17 K",
        "fuel_species": "H2(L)", "T_fuel": 20.27,
        "fuel_source": "CEA thermo.inp H2(L): McBride 1996 pp84,92; h -9012 J/mol at 20.27 K",
        "pc_range": (1.0e6, 8.0e6), "of_range": (3.5, 8.0),
        "domain_note": "O/F window carried over from the v1 catalog",
    },
    "n2o4_mmh": {
        "propellant": "N2O4/MMH", "oxidizer": "N2O4", "fuel": "MMH",
        "ox_species": "N2O4(L)", "T_ox": 298.15,
        "ox_source": "CEA thermo.inp N2O4(L): McBride 1996 pp85,93; h -17549 J/mol at 298.15 K",
        "fuel_species": "CH6N2(L)", "T_fuel": 298.15,
        "fuel_source": "CEA thermo.inp CH6N2(L): TRC(12/93) p9220; h 54200 J/mol at 298.15 K",
        "pc_range": (1.0e6, 8.0e6), "of_range": (1.3, 2.8),
        "domain_note": "O/F window carried over from the v1 catalog",
    },
}

BLOCKED_PAIRS = [{
    "propellant": "N2O/Ethanol",
    "status": "blocked_state_selection",
    "reason": ("NASA CEA thermo.inp carries N2O only as the 298.15 K gas (Gurvich 1989); "
               "there is no N2O(L) reactant entry, so the oxidizer inlet state must be "
               "selected and documented before a production table can be generated. "
               "Use chamber_property_table='constant' with labelled constants."),
}]

#: SP-125 (Huzel & Huang, NASA SP-125, 1967) PDF p. 94 LOX/RP-1 frozen example.
SP125_CHECK = {
    "source": "NASA SP-125 PDF p. 94 (propulsion_texts/19710019929.pdf)",
    "Pc_bar": 68.948, "OF": 2.35,
    "Tc_K": 6460.0 / 1.8, "M": 22.5, "gamma": 1.222, "cstar_m_s": 5810.0 * 0.3048,
    "tolerances": {"Tc_K": 5e-3, "M": 5e-3, "gamma": 1e-2, "cstar_m_s": 5e-3},
}


class GenerationError(RuntimeError):
    """A strict solve or a validation gate failed; nothing is written."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


# --------------------------------------------------------------------------- #
# Strict CEA access                                                            #
# --------------------------------------------------------------------------- #
class CEAPair:
    def __init__(self, key: str):
        import cea  # deferred: optional tool dependency

        version = getattr(cea, "__version__", "unknown")
        if version != CEA_REQUIRED_VERSION:
            raise GenerationError(
                f"cea=={CEA_REQUIRED_VERSION} is pinned (found {version}); re-validate "
                "the recipe before upgrading (transport+frozen defect, product sets)"
            )
        self.cea = cea
        self.key = key
        self.cfg = PAIRS[key]
        names = [str(self.cfg["fuel_species"]), str(self.cfg["ox_species"])]
        self.reac = cea.Mixture(names)
        self.prod = cea.Mixture(names, products_from_reactants=True)
        self.T_reac = np.array([float(self.cfg["T_fuel"]), float(self.cfg["T_ox"])])
        self.fuel_w = np.array([1.0, 0.0])
        self.ox_w = np.array([0.0, 1.0])
        self.solves = 0

    def _weights_hc(self, of: float):
        w = self.reac.of_ratio_to_weights(self.ox_w, self.fuel_w, float(of))
        hc = self.reac.calc_property(self.cea.ENTHALPY, w, self.T_reac) / self.cea.R
        return w, hc

    def solve(self, pc_pa: float, of: float, *, n_frz: int | None, transport: bool,
              supar: Sequence[float]):
        cea = self.cea
        solver = cea.RocketSolver(self.prod, reactants=self.reac, transport=transport)
        sol = cea.RocketSolution(solver)
        w, hc = self._weights_hc(of)
        label = (f"{self.cfg['propellant']} Pc={pc_pa:.6g} Pa O/F={of:.6g} "
                 f"n_frz={n_frz} transport={transport}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                solver.solve(sol, w, float(pc_pa) / 1.0e5, supar=list(supar), hc=hc,
                             iac=True, n_frz=n_frz)
        except (RuntimeWarning, RuntimeError, ValueError) as exc:
            raise GenerationError(f"CEA solve failed: {label}: {exc}") from exc
        self.solves += 1
        expected = 2 + len(supar)
        if not (sol.converged and sol.last_error == cea.SUCCESS and sol.num_pts == expected):
            raise GenerationError(
                f"CEA solve not accepted: {label}: converged={sol.converged} "
                f"last_error={sol.last_error} num_pts={sol.num_pts} (expected {expected})"
            )
        names = ["T", "P", "M", "MW", "gamma_s", "cp_fr", "c_star", "Isp_vacuum", "ae_at"]
        if transport:
            names += ["cv_fr", "viscosity", "conductivity_fr", "Pr_fr"]
        values = {name: np.asarray(getattr(sol, name), dtype=float) for name in names}
        for name, arr in values.items():
            if arr.shape[0] != expected or not np.all(np.isfinite(arr)):
                raise GenerationError(f"CEA returned non-finite/short {name}: {label}")
        ae = values["ae_at"][2:]
        # CEA iterates the supersonic area ratio to its own convergence
        # tolerance (observed |error| ~1e-5 relative); 1e-4 detects a dropped
        # or garbled station, which is what this check is for.
        if not np.allclose(ae, np.asarray(supar), rtol=AREA_RATIO_RTOL, atol=0.0):
            raise GenerationError(f"CEA exit area ratios {ae} != requested {supar}: {label}")
        return values

    def node(self, pc_pa: float, of: float, *, supar: Sequence[float] = EPS_REF) -> dict:
        a = self.solve(pc_pa, of, n_frz=None, transport=True, supar=supar)
        b = self.solve(pc_pa, of, n_frz=1, transport=False, supar=supar)
        cp = a["cp_fr"][0] * 1.0e3
        cv = a["cv_fr"][0] * 1.0e3
        if cv <= 0.0:
            raise GenerationError(f"cv_fr <= 0 at chamber, Pc={pc_pa}, O/F={of}")
        out = {
            "Tc": a["T"][0],
            "MW": a["M"][0],
            "gamma_fr": cp / cv,
            "cp_fr": cp,
            "mu": a["viscosity"][0] * 1.0e-4,          # millipoise -> Pa s
            "k_fr": a["conductivity_fr"][0] * 0.1,     # mW/(cm K) -> W/(m K)
            "Pr_fr": a["Pr_fr"][0],
            "gamma_s_eq": a["gamma_s"][0],
            "cstar_eq": a["c_star"][0],
            "cstar_fr": b["c_star"][0],
        }
        diag = {
            "MW_reported": a["MW"][0],
            "gamma_s_frozen_station": b["gamma_s"][0],
            "Tc_frozen_solve": b["T"][0],
            "Isp_vac_eq": a["Isp_vacuum"][2:] / G0_M_S2,
            "Isp_vac_fr": b["Isp_vacuum"][2:] / G0_M_S2,
            "Pe_over_Pc_fr": b["P"][2:] / b["P"][0],
        }
        return {"fields": out, "diag": diag}


# --------------------------------------------------------------------------- #
# Gates                                                                        #
# --------------------------------------------------------------------------- #
def _node_gates(fields: Mapping[str, float], diag: Mapping[str, float], where: str) -> None:
    R = R_UNIVERSAL_J_KMOL_K / fields["MW"]
    cstar_cpg = float(ct.cpg_cstar(fields["gamma_fr"], R, fields["Tc"]))
    checks = {
        "cpg_cstar_vs_cea_frozen_relative": abs(cstar_cpg / fields["cstar_fr"] - 1.0),
        "pr_consistency_relative": abs(
            fields["mu"] * fields["cp_fr"] / fields["k_fr"] / fields["Pr_fr"] - 1.0),
        "condensed_phase_M_vs_MW_relative": abs(fields["MW"] / diag["MW_reported"] - 1.0),
        "gamma_fr_vs_frozen_station_gamma_s_relative": abs(
            fields["gamma_fr"] / diag["gamma_s_frozen_station"] - 1.0),
        "Tc_equilibrium_vs_frozen_solve_relative": abs(
            fields["Tc"] / diag["Tc_frozen_solve"] - 1.0),
    }
    for name, value in checks.items():
        if not value <= GATES[name]:
            raise GenerationError(f"gate {name} failed at {where}: {value:.3e} > {GATES[name]:.1e}")


def _spline_eval(lnpc_nodes, of_nodes, Z, lnpc, of, dx=0, dy=0):
    from scipy.interpolate import RectBivariateSpline

    spline = RectBivariateSpline(lnpc_nodes, of_nodes, Z, kx=3, ky=3, s=0)
    return spline.ev(lnpc, of, dx=dx, dy=dy)


def _holdout_points(pc_range, of_range, count, seed):
    rng = np.random.default_rng(seed)
    lnpc = rng.uniform(math.log(pc_range[0]), math.log(pc_range[1]), count)
    of = rng.uniform(of_range[0], of_range[1], count)
    # keep the FD stencil strictly inside the box
    margin_ln = 0.02 * math.log(pc_range[1] / pc_range[0])
    margin_of = 0.02 * (of_range[1] - of_range[0])
    lnpc = np.clip(lnpc, math.log(pc_range[0]) + margin_ln, math.log(pc_range[1]) - margin_ln)
    of = np.clip(of, of_range[0] + margin_of, of_range[1] - margin_of)
    return np.exp(lnpc), of


def generate_pair(key: str, *, log=print) -> dict:
    cfg = PAIRS[key]
    pair = CEAPair(key)
    pc_range = tuple(float(v) for v in cfg["pc_range"])
    of_range = tuple(float(v) for v in cfg["of_range"])
    t0 = time.perf_counter()

    # hold-out reference (independent of the grid)
    hp, ho = _holdout_points(pc_range, of_range, HOLDOUT_COUNT, HOLDOUT_SEED)
    ref = np.zeros((HOLDOUT_COUNT, len(ct.CHAMBER_FIELDS)))
    for k in range(HOLDOUT_COUNT):
        nd = pair.node(hp[k], ho[k], supar=(5.0,))
        _node_gates(nd["fields"], nd["diag"], f"holdout Pc={hp[k]:.6g} O/F={ho[k]:.6g}")
        ref[k] = [nd["fields"][f] for f in ct.CHAMBER_FIELDS]

    # FD gradients (fixed step: 1 % of a 13 x 17 cell)
    m0, n0 = GRID_SEQUENCE[0]
    h_ln = FD_FRACTION * math.log(pc_range[1] / pc_range[0]) / (m0 - 1)
    h_of = FD_FRACTION * (of_range[1] - of_range[0]) / (n0 - 1)
    G = GRADIENT_COUNT
    fd = np.zeros((G, 2, len(ct.CHAMBER_FIELDS)))
    for k in range(G):
        lp = math.log(hp[k])

        def vals(lnp, o):
            nd = pair.node(math.exp(lnp), o, supar=(5.0,))
            return np.array([nd["fields"][f] for f in ct.CHAMBER_FIELDS])

        fd[k, 0] = (vals(lp + h_ln, ho[k]) - vals(lp - h_ln, ho[k])) / (2.0 * h_ln)
        fd[k, 1] = (vals(lp, ho[k] + h_of) - vals(lp, ho[k] - h_of)) / (2.0 * h_of)

    attempts = []
    for m, n in GRID_SEQUENCE:
        pc_nodes = np.geomspace(pc_range[0], pc_range[1], m)
        pc_nodes[0], pc_nodes[-1] = pc_range          # exact endpoints
        of_nodes = np.linspace(of_range[0], of_range[1], n)
        lnpc_nodes = np.log(pc_nodes)
        F = {f: np.zeros((m, n)) for f in ct.CHAMBER_FIELDS}
        E = len(EPS_REF)
        iv_eq = np.zeros((m, n, E))
        iv_fr = np.zeros((m, n, E))
        pe_fr = np.zeros((m, n, E))
        for i, pc in enumerate(pc_nodes):
            for j, of in enumerate(of_nodes):
                nd = pair.node(pc, of)
                _node_gates(nd["fields"], nd["diag"], f"node Pc={pc:.6g} O/F={of:.6g}")
                for f in ct.CHAMBER_FIELDS:
                    F[f][i, j] = nd["fields"][f]
                iv_eq[i, j] = nd["diag"]["Isp_vac_eq"]
                iv_fr[i, j] = nd["diag"]["Isp_vac_fr"]
                pe_fr[i, j] = nd["diag"]["Pe_over_Pc_fr"]
        holdout = {}
        grads = {}
        passed = True
        for idx, f in enumerate(ct.CHAMBER_FIELDS):
            est = _spline_eval(lnpc_nodes, of_nodes, F[f], np.log(hp), ho)
            rel = np.abs(est - ref[:, idx]) / np.abs(ref[:, idx])
            holdout[f] = {"max_relative_error": float(rel.max()),
                          "rms_relative_error": float(np.sqrt(np.mean(rel ** 2)))}
            passed &= bool(rel.max() <= GATES["holdout_max_relative_error"])
            g = {}
            for axis, (dx, dy) in enumerate(((1, 0), (0, 1))):
                est_g = _spline_eval(lnpc_nodes, of_nodes, F[f], np.log(hp[:G]), ho[:G], dx, dy)
                err = np.abs(est_g - fd[:, axis, idx])
                scale = float(np.mean(np.abs(fd[:, axis, idx])))
                ratio = float(err.max() / scale) if scale > 0.0 else 0.0
                g["d_dlnPc" if axis == 0 else "d_dOF"] = {
                    "max_error_over_mean_abs_gradient": ratio,
                    "mean_abs_gradient": scale,
                }
                passed &= bool(ratio <= GATES["gradient_max_error_over_mean_abs_gradient"])
            grads[f] = g
        worst_h = max(v["max_relative_error"] for v in holdout.values())
        worst_g = max(a["max_error_over_mean_abs_gradient"] for v in grads.values() for a in v.values())
        attempts.append({"grid": [m, n], "passed": passed, "worst_holdout_relative": worst_h,
                         "worst_gradient_ratio": worst_g})
        log(f"[{key}] grid {m}x{n}: holdout max {worst_h:.2e}, gradient ratio {worst_g:.3f}, "
            f"{'PASS' if passed else 'refine'}")
        if passed:
            break
    else:
        raise GenerationError(f"{key}: no grid in {GRID_SEQUENCE} passed the gates: {attempts}")

    # CPG model-form error vs CEA frozen (validation arrays)
    R_nodes = R_UNIVERSAL_J_KMOL_K / F["MW"]
    cstar_cpg = ct.cpg_cstar(F["gamma_fr"], R_nodes, F["Tc"])
    cstar_err = cstar_cpg / F["cstar_fr"] - 1.0
    model_form = {"cstar_cpg_vs_cea_frozen": {"min": float(cstar_err.min()),
                                               "max": float(cstar_err.max())}}
    for e, eps in enumerate(EPS_REF):
        isp_err = np.zeros((m, n))
        pe_err = np.zeros((m, n))
        for i in range(m):
            for j in range(n):
                cf, pr = ct.cpg_vacuum_performance(F["gamma_fr"][i, j], eps)
                isp_err[i, j] = cf * cstar_cpg[i, j] / G0_M_S2 / iv_fr[i, j, e] - 1.0
                pe_err[i, j] = pr / pe_fr[i, j, e] - 1.0
        model_form[f"eps_{eps:g}"] = {
            "Isp_vac_cpg_vs_cea_frozen": {"min": float(isp_err.min()), "max": float(isp_err.max())},
            "Pe_cpg_vs_cea_frozen": {"min": float(pe_err.min()), "max": float(pe_err.max())},
        }

    sp125 = None
    if key == "lox_rp1":
        b = pair.solve(SP125_CHECK["Pc_bar"] * 1.0e5, SP125_CHECK["OF"], n_frz=1,
                       transport=False, supar=(5.0,))
        got = {"Tc_K": float(b["T"][0]), "M": float(b["M"][0]),
               "gamma": float(b["gamma_s"][0]), "cstar_m_s": float(b["c_star"][0])}
        rel = {k: got[k] / SP125_CHECK[k] - 1.0 for k in got}
        ok = all(abs(rel[k]) <= SP125_CHECK["tolerances"][k] for k in rel)
        sp125 = {"reference": {k: SP125_CHECK[k] for k in got}, "cea": got,
                 "relative_difference": rel, "tolerances": SP125_CHECK["tolerances"],
                 "source": SP125_CHECK["source"], "passed": ok}
        if not ok:
            raise GenerationError(f"SP-125 cross-check failed: {sp125}")
        log(f"[{key}] SP-125 p94 check: {rel}")

    arrays = {"Pc_grid": pc_nodes, "OF_grid": of_nodes, **F,
              "eps_ref": np.asarray(EPS_REF), "Isp_vac_fr": iv_fr, "Isp_vac_eq": iv_eq,
              "Pe_over_Pc_fr": pe_fr, "holdout_Pc": hp, "holdout_OF": ho, "holdout_values": ref}
    return {"key": key, "arrays": arrays, "attempts": attempts, "holdout": holdout,
            "gradients": grads, "model_form": model_form, "sp125": sp125,
            "solves": pair.solves, "wall_s": time.perf_counter() - t0, "cea": pair.cea}


def _metadata(result: dict) -> dict:
    cea = result["cea"]
    key = result["key"]
    cfg = PAIRS[key]
    pkg = Path(cea.__file__).resolve().parent
    script = Path(__file__).resolve()
    import scipy

    arrays = result["arrays"]
    return {
        "schema": ct.CHAMBER_TABLE_SCHEMA,
        "schema_version": ct.CHAMBER_TABLE_SCHEMA_VERSION,
        "propellant": cfg["propellant"],
        "oxidizer": cfg["oxidizer"],
        "fuel": cfg["fuel"],
        "of_convention": ct.OF_CONVENTION,
        "units": dict(ct.FIELD_UNITS),
        "fields": list(ct.CHAMBER_FIELDS),
        "interpolation": dict(ct.INTERPOLATION),
        "gamma_definition": ct.GAMMA_DEFINITION,
        "thermochemistry_mode": ct.THERMOCHEMISTRY_MODE,
        "baseline": ct.THERMO_BASELINE,
        "source_class": "generated",
        "domain": {"Pc_Pa": list(cfg["pc_range"]), "OF": list(cfg["of_range"]),
                   "note": cfg["domain_note"]},
        "grid": {"Pc_nodes": int(arrays["Pc_grid"].size), "OF_nodes": int(arrays["OF_grid"].size),
                 "Pc_spacing": "geometric (uniform in ln Pc)", "OF_spacing": "uniform"},
        "tool": {
            "name": "NASA CEA (Chemical Equilibrium with Applications)",
            "python_package": "cea", "version": getattr(cea, "__version__", "unknown"),
            "license": "Apache-2.0", "url": "https://github.com/nasa/cea",
            "docs": "https://nasa.github.io/cea/",
            "thermo_lib_sha256": _sha256_file(pkg / "data" / "thermo.lib"),
            "trans_lib_sha256": _sha256_file(pkg / "data" / "trans.lib"),
            "R_internal_J_kmol_K": float(cea.R),
            "thermo_database": "NASA TP-2002-211556 (McBride, Zehe, Gordon) via thermo.lib",
            "transport_database": "Svehla NASA TM-4647 and species literature via trans.lib",
        },
        "reactants": [
            {"role": "oxidizer", "cea_species": cfg["ox_species"], "T_K": cfg["T_ox"],
             "source": cfg["ox_source"]},
            {"role": "fuel", "cea_species": cfg["fuel_species"], "T_K": cfg["T_fuel"],
             "source": cfg["fuel_source"]},
        ],
        "chamber_enthalpy": "hc = sum_i w_i h_i(T_i) / R  (cea Mixture.calc_property(ENTHALPY))",
        "products": "products_from_reactants=True (full CEA product set for the reactant elements)",
        "recipe": {
            "solve_a": ("RocketSolver(transport=True), shifting equilibrium, iac=True, "
                        f"supar={list(EPS_REF)}: chamber Tc, M(=1/n), cp_fr, cv_fr, viscosity, "
                        "conductivity_fr, Pr_fr, gamma_s, c_star; Isp_vacuum at supar"),
            "solve_b": ("RocketSolver(transport=False), n_frz=1 (composition frozen at the "
                        "combustion chamber; RP-1311 Part II PDF p50), iac=True, "
                        f"supar={list(EPS_REF)}: c_star, Isp_vacuum, P at supar"),
            "never": "transport=True with a frozen station (CEA 3.3.4 defect; scout t6.py)",
            "strict": ("warnings->errors; converged; last_error==SUCCESS; num_pts==2+len(supar); "
                       "finite; ae_at matches supar"),
            "unit_conversions": "cp,cv kJ/(kg K)*1e3; viscosity mP*1e-4; conductivity mW/(cm K)*0.1; "
                                "Pc Pa/1e5 bar; Isp m/s / 9.80665",
            "gamma_fr": "cp_fr/cv_fr of solve (a) at the chamber",
        },
        "Ru_basis": {"R_UNIVERSAL_J_KMOL_K": R_UNIVERSAL_J_KMOL_K,
                     "source": "CODATA 2018 exact (lrekit.core.constants)",
                     "cea_internal_R": float(cea.R),
                     "relative_difference": float(cea.R) / R_UNIVERSAL_J_KMOL_K - 1.0},
        "gates": {
            "thresholds": dict(GATES),
            "grid_attempts": result["attempts"],
            "holdout": {"count": HOLDOUT_COUNT, "seed": HOLDOUT_SEED,
                        "reference": "CEA at seeded random interior points (not grid nodes)",
                        "per_field": result["holdout"]},
            "gradients": {"count": GRADIENT_COUNT, "fd_step_fraction_of_13x17_cell": FD_FRACTION,
                          "axes": "d/dlnPc and d/dOF", "per_field": result["gradients"]},
            "sp125_crosscheck": result["sp125"],
            "interpolant_used_by_gate": "scipy RectBivariateSpline(kx=3, ky=3, s=0) on (ln Pc, O/F)",
        },
        "cpg_model_form_error": {
            "definition": ("calorically perfect frozen model (gamma_fr, Ru/M, Tc) vs CEA n_frz=1; "
                           "relative difference (CPG/CEA - 1) over all grid nodes"),
            "values": result["model_form"],
        },
        "generator": {
            "script": "scripts/generate_chamber_tables.py",
            "script_sha256": _sha256_file(script),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cea_solves": result["solves"],
            "wall_s": round(result["wall_s"], 3),
        },
    }


def write_pair(result: dict, out_dir: Path) -> dict:
    key = result["key"]
    cfg = PAIRS[key]
    meta = _metadata(result)
    npz = out_dir / f"{key}_chamber_v2.npz"
    side = out_dir / f"{key}_chamber_v2.json"
    content_sha, file_sha = ct.write_chamber_table(npz, result["arrays"], meta)
    # Round-trip through the runtime reader before declaring success.
    ct.read_chamber_table(npz, label=str(npz))
    sidecar = {"note": ("Human-readable copy of the metadata embedded in the .npz; the "
                        "npz metadata_json is authoritative and content-hashed."),
               "resource": npz.name, "content_sha256": content_sha, "file_sha256": file_sha,
               "metadata": meta}
    side.write_text(json.dumps(sidecar, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    arrays = result["arrays"]
    return {
        "propellant": cfg["propellant"],
        "pair": {"oxidizer": cfg["oxidizer"], "fuel": cfg["fuel"]},
        "resource": npz.name,
        "metadata_resource": side.name,
        "domain": {"Pc_Pa": {"min": float(arrays["Pc_grid"][0]), "max": float(arrays["Pc_grid"][-1])},
                   "OF": {"min": float(arrays["OF_grid"][0]), "max": float(arrays["OF_grid"][-1])}},
        "grid": {"Pc_nodes": int(arrays["Pc_grid"].size), "OF_nodes": int(arrays["OF_grid"].size)},
        "table": {"schema": ct.CHAMBER_TABLE_SCHEMA, "schema_version": ct.CHAMBER_TABLE_SCHEMA_VERSION,
                  "thermochemistry_mode": ct.THERMOCHEMISTRY_MODE,
                  "gamma_definition": ct.GAMMA_DEFINITION,
                  "content_sha256": content_sha, "file_sha256": file_sha},
        "generator": {"tool": "cea", "version": meta["tool"]["version"],
                      "script_sha256": meta["generator"]["script_sha256"]},
        "validation": {
            "status": "passed",
            "gate": "ibr54_heldout_values_and_cea_fd_gradients",
            "holdout_points": HOLDOUT_COUNT,
            "worst_holdout_relative_error": max(v["max_relative_error"] for v in result["holdout"].values()),
            "worst_gradient_ratio": max(a["max_error_over_mean_abs_gradient"]
                                        for v in result["gradients"].values() for a in v.values()),
        },
    }


def write_catalog(entries: Sequence[dict], out_dir: Path) -> Path:
    path = out_dir / "catalog_v2.json"
    existing = {}
    if path.is_file():
        for entry in json.loads(path.read_text(encoding="utf-8")).get("tables", []):
            existing[entry["propellant"]] = entry
    for entry in entries:
        existing[entry["propellant"]] = entry
    order = [PAIRS[k]["propellant"] for k in PAIRS]
    tables = [existing[name] for name in order if name in existing]
    manifest = {
        "manifest_schema_version": 2,
        "catalog_version": _dt.date.today().isoformat(),
        "table_format": ct.CHAMBER_TABLE_SCHEMA,
        "generator": "scripts/generate_chamber_tables.py",
        "tables": tables,
        "blocked_pairs": BLOCKED_PAIRS,
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return path


def verify_cells(keys: Sequence[str], count: int, table_dir: Path, *, tol: float = 1.0e-6,
                 seed: int = 7) -> list[dict]:
    """Re-solve ``count`` seeded grid nodes with CEA and compare to the table."""

    report = []
    for key in keys:
        data = ct.read_chamber_table(table_dir / f"{key}_chamber_v2.npz", label=key)
        pair = CEAPair(key)
        rng = np.random.default_rng(seed)
        pc = data.arrays["Pc_grid"]
        of = data.arrays["OF_grid"]
        for _ in range(count):
            i = int(rng.integers(pc.size))
            j = int(rng.integers(of.size))
            nd = pair.node(float(pc[i]), float(of[j]))
            worst = max(abs(nd["fields"][f] / data.arrays[f][i, j] - 1.0) for f in ct.CHAMBER_FIELDS)
            report.append({"pair": key, "i": i, "j": j, "worst_relative": float(worst),
                           "passed": bool(worst <= tol)})
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", default="all", help="comma list of " + ",".join(PAIRS) + " or 'all'")
    ap.add_argument("--out-dir", default=str(REPO / "src/lrekit/data/cea_tables"))
    ap.add_argument("--verify-cells", type=int, default=0,
                    help="re-solve N seeded grid nodes of the existing tables instead of generating")
    args = ap.parse_args(argv)
    keys = list(PAIRS) if args.pairs == "all" else [k.strip() for k in args.pairs.split(",")]
    unknown = [k for k in keys if k not in PAIRS]
    if unknown:
        ap.error(f"unknown pairs {unknown}")
    out_dir = Path(args.out_dir)
    if args.verify_cells:
        report = verify_cells(keys, args.verify_cells, out_dir)
        print(json.dumps(report, indent=1))
        return 0 if all(r["passed"] for r in report) else 1
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for key in keys:
        result = generate_pair(key)
        entries.append(write_pair(result, out_dir))
        print(f"[{key}] wrote {entries[-1]['resource']} ({result['solves']} CEA solves, "
              f"{result['wall_s']:.1f} s)")
    print(f"catalog: {write_catalog(entries, out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
