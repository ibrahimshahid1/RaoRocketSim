#!/usr/bin/env python3
"""Offline RP-1 coolant property-table generator (host-only; needs CoolProp).

What this writes
----------------
``src/lrekit/data/coolant_tables/rp1_coolant_interim_v1.npz`` (+ ``.json``
metadata) and ``catalog_v1.json`` (content and file SHA-256 pins).  Runtime
lrekit reads the table through ``lrekit.optimization.coolant_properties``; it
never imports CoolProp for RP-1.

Model (``--backend ecs_c12_huber2009_nist_calibrated``, the default)
-------------------------------------------------------------------
This is an INTERIM, DERIVED model -- **not** the Huber et al. (2009) multi-fluid
surrogate.  The Huber 2009 REFPROP fluid files "can be obtained from the
authors" (Huber, Lemmon, Ott & Bruno, Energy & Fuels 23 (2009) 3083, PDF p.3);
three of the four component equations of state, the ECS shape factors and the
binary parameters are not public.  Until they arrive (owner action) the table
is generated from a one-fluid **extended corresponding states (ECS)** model:

* reference fluid: n-dodecane in CoolProp HEOS -- equation of state of Lemmon &
  Huber, Energy & Fuels 18 (2004) 960; viscosity and thermal conductivity of
  Huber, Laesecke & Perkins, Energy & Fuels 18 (2004) 968.  n-Dodecane is both
  a surrogate component (0.183 mol) and Huber's ECS reference fluid (PDF p.3).
* conformal (critical-point) scaling to the Huber 2009 RP-1 surrogate's
  calculated pseudo-critical point, Table 3 (PDF p.4): Tc = 677 K,
  rho_c = 235 kg/m3, M = 163.5 g/mol.  f = Tc/Tc0, h = rho_c0/rho_c (molar).
  Corresponding state: T0 = T/f, p0 = p*h/f, rho0 = rho_ref(T0, p0),
  rho = M*rho0/h.  Transport scales with F_eta = f^1/2 h^-2/3 (M/M0)^1/2 and
  F_lambda = f^1/2 h^-2/3 (M0/M)^1/2 (the classical one-fluid ECS factors).
* calibration -- at most two coefficients per property, fitted by least
  squares ONLY to NIST measurements of typical RP-1:
    - density: two-coefficient density shape factor, h_eff = h*(1 + d0 +
      d1*(T - 370 K)/100 K), fitted to Outcalt, Laesecke & Brumback,
      J. Propul. Power 25(5) 2009, Table 2 (270-470 K, 0.5-40 MPa; extrapolated
      0.083 MPa rows excluded);
    - viscosity: one constant factor on F_eta, fitted to Outcalt 2009 Table 4
      (293-373 K, 0.083 MPa).  The uncalibrated ECS already has the measured
      slope (+3.3 ... +4.5 %), so a second (temperature) coefficient is not
      supported by a 80 K data span and would extrapolate unphysically;
    - thermal conductivity: one constant factor on F_lambda, fitted to NISTIR
      6646 Table 10 radiation-corrected values at Te <= 600 K (NISTIR excluded
      T > 600 K from its own fit because of decomposition, PDF p.7);
    - cp: one constant factor on the reference per-mass cp at the
      corresponding state, fitted to the single SP-125 point (PDF p.119:
      0.5 Btu/lb-F = 2093.4 J/kg-K at 600 R = 333.3 K).  NO public measured
      RP-1 cp exists (NISTIR 6646 sec. 5: "privately communicated"); flagged;
    - speed of sound: one constant factor on the conformally scaled reference
      sound speed, fitted to Outcalt 2009 Table 1 (278-343 K, 0.083 MPa).
* independent validation: Outcalt Table 1 density (different instrument from
  Table 2), Huber 2009 Table 3 anchors (surrogate-computed, quoted with the
  paper's 0.4/2/4/2 % uncertainty), NISTIR 6646 Tables 8, 11 and 12, and the
  NISTIR T10 650 K isotherm.

Table: (T, ln p) on T 270-800 K (Huber 2009 estimated validity limit, PDF p.6)
dense above 550 K, and p 2.3-20 MPa -- the single-phase branch above the
surrogate's 2.21 MPa critical pressure (the calibrated ECS critical pressure is
lower still), so the table never crosses a saturation line.  Fields rho, cp,
mu, k, w; the runtime interpolant is a C2 tensor not-a-knot cubic spline in
(T, ln p) on log-transformed fields.  The generator refuses to write unless a
seeded hold-out of >= 400 off-node points reproduces the backend to <= 1e-3
relative on every field, using exactly that interpolant (scipy
RectBivariateSpline kx=ky=3, s=0: the FITPACK interpolating bicubic, equal to
the runtime spline to ~1e-14 at the hold-out points).

Pluggable backend: ``--backend huber2009_refprop_files`` is the target model
(REFPROP/teqp + NISTIR 6650 ECS transport).  It raises until the NIST fluid
files and their redistribution terms are in hand.

Run (scratch venv only; never install into .venv-jax)::

    builds/ibr54/venv-tools/bin/python scripts/generate_rp1_coolant_table.py \
        --out-dir src/lrekit/data/coolant_tables
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
# Pure-NumPy shared format module (no JAX/CoolProp): one writer, one reader,
# one content hash for the generator and both runtime pipelines.
from lrekit.components.cooling import coolant_table as ctab  # noqa: E402

SCHEMA = ctab.COOLANT_TABLE_SCHEMA
TABLE_ID = "rp1_coolant_interim_v1"
BACKEND_ECS = "ecs_c12_huber2009_nist_calibrated"
BACKEND_HUBER = "huber2009_refprop_files"
FIELDS = ctab.COOLANT_FIELDS
UNITS = dict(ctab.FIELD_UNITS)
REF_DATA = REPO / "src/lrekit/data/coolant_tables/reference_data"

# --------------------------------------------------------------------------- #
# Literature constants (every value carries its source)                        #
# --------------------------------------------------------------------------- #
HUBER2009 = {
    "citation": ("Huber, M. L.; Lemmon, E. W.; Ott, L. S.; Bruno, T. J., "
                 "'Preliminary Surrogate Mixture Models for the Thermophysical "
                 "Properties of Rocket Propellants RP-1 and RP-2', Energy & Fuels "
                 "23 (2009) 3083-3088, doi:10.1021/ef900216z"),
    "local_pdf": "propulsion_texts/huber2009.pdf",
    "table3_pdf_page": 4,
    "composition_table2_mole_fraction": {
        "alpha-methyldecalin": 0.354, "5-methylnonane": 0.150,
        "n-dodecane": 0.183, "heptylcyclohexane": 0.313},
    # Table 3 (PDF p.4), RP-1 surrogate, calculated by the mixture model.
    "Tc_K": 677.0, "pc_Pa": 2210.0e3, "rho_c_kg_m3": 235.0,
    "M_kg_mol": 0.1635,
    "anchor_T_K": 288.7, "anchor_p_Pa": 101325.0,
    "anchor_rho_kg_m3": 808.1, "anchor_w_m_s": 1330.9,
    "anchor_k_W_mK": 0.11276, "anchor_mu_Pa_s": 1.90e-3,
    # Abstract (PDF p.1): 95 % confidence representation of the measured data.
    "stated_uncertainty_pct": {"rho": 0.4, "w": 2.0, "mu": 2.0, "k": 4.0},
    # Conclusions (PDF p.6): "estimated to be valid for temperatures to 800 K
    # and pressures to 60 MPa".
    "estimated_validity": {"T_max_K": 800.0, "p_max_Pa": 60.0e6},
}
SP125_CP = {
    "citation": "NASA SP-125 (Huzel & Huang 1971), PDF p.119 sample calc. 4-3",
    "local_pdf": "propulsion_texts/19710019929.pdf", "pdf_page": 119,
    "quote": "RP-1 at 600 R has the following properties: ... Cp = 0.5 Btu/lb-deg F",
    "T_K": 600.0 / 1.8, "cp_J_kgK": 0.5 * 4186.8,
    # SP-125 gives no pressure; the cp point is evaluated at 1 atm and the
    # 2.3-20 MPa spread at 333 K is recorded in the metadata.
    "p_Pa_assumed": 101325.0,
    "single_point": True,
}
SP125_MU = {  # independent (non-gating) comparison only, SP-125 PDF p.119
    # SP-125 writes viscosity in lb/(in s) with lb = pound-mass:
    # 1 lbm/(in s) = 0.45359237 kg / 0.0254 m / s = 17.858 Pa s.
    "T_K": 600.0 / 1.8, "mu_Pa_s": 4.16e-5 * 0.45359237 / 0.0254,
    "T_wall_K": 1000.0 / 1.8, "mu_wall_Pa_s": 0.416e-5 * 0.45359237 / 0.0254,
}

TABLE_T_MIN, TABLE_T_MAX = 270.0, 800.0
TABLE_P_MIN, TABLE_P_MAX = 2.3e6, 20.0e6
CALIB_DENSITY_TREF = 370.0      # numerical choice: centre of the 270-470 K data
CONDUCTIVITY_FIT_T_MAX = 600.0  # NISTIR 6646 own fit limit (decomposition)
MU_MONOTONE_T_MAX = 650.0       # liquid-like side at every table pressure


# --------------------------------------------------------------------------- #
# Reference data                                                               #
# --------------------------------------------------------------------------- #
def _read_csv(name: str) -> list[dict[str, str]]:
    path = REF_DATA / name
    with path.open() as fh:
        rows = [l for l in fh if not l.startswith("#")]
    return list(csv.DictReader(rows))


def load_reference_data() -> dict[str, np.ndarray]:
    d2 = _read_csv("outcalt2009_table2_rp1_density.csv")
    d2 = [r for r in d2 if r["extrapolated"] == "0"]
    d2x = [r for r in _read_csv("outcalt2009_table2_rp1_density.csv")
           if r["extrapolated"] == "1"]
    t1 = _read_csv("outcalt2009_table1_rp1_density_sound.csv")
    t4 = _read_csv("outcalt2009_table4_rp1_viscosity.csv")
    k10 = _read_csv("nistir6646_table10_rp1_conductivity.csv")
    n11 = _read_csv("nistir6646_table11_rp1_kinematic_viscosity_other_samples.csv")
    n12 = _read_csv("nistir6646_table12_rp1_viscosity_density_product.csv")
    f = lambda rows, key, scale=1.0: np.array([float(r[key]) * scale for r in rows])
    return {
        "dens_T": f(d2, "T_K"), "dens_p": f(d2, "p_MPa", 1e6), "dens_rho": f(d2, "rho_kg_m3"),
        "densx_T": f(d2x, "T_K"), "densx_p": f(d2x, "p_MPa", 1e6), "densx_rho": f(d2x, "rho_kg_m3"),
        "t1_T": f(t1, "T_K"), "t1_p": f(t1, "p_MPa", 1e6), "t1_rho": f(t1, "rho_kg_m3"),
        "t1_w": f(t1, "w_m_s"),
        "visc_T": f(t4, "T_K"), "visc_p": f(t4, "p_MPa", 1e6), "visc_mu": f(t4, "eta_mPa_s", 1e-3),
        "cond_T": f(k10, "Te_K"), "cond_p": f(k10, "Pe_MPa", 1e6), "cond_k": f(k10, "lam_c_W_mK"),
        "n11_T": f(n11, "T_K"), "n11_p": f(n11, "p_MPa", 1e6), "n11_nu": f(n11, "nu_mm2_s", 1e-6),
        "n11_sample": np.array([r["sample"] for r in n11]),
        "n12_T": f(n12, "T_K"), "n12_p": f(n12, "p_MPa", 1e6),
        "n12_etarho": f(n12, "eta_rho_kg2_m4_s"),
        # NISTIR 6646 Table 8 (PDF p.41), original sample, under N2, ~83.6 kPa.
        "n8_T": np.array([2.902, 2.899, 2.892, 23.283, 23.319, 23.355, 25.066,
                          25.072, 25.083, 43.115, 43.109, 43.050]) + 273.15,
        "n8_p": np.array([83.59, 83.59, 83.59, 83.72, 83.69, 83.67, 83.07, 83.10,
                          83.10, 83.07, 83.10, 83.10]) * 1e3,
        "n8_rho": np.array([813.18, 813.30, 813.28, 799.01, 799.09, 799.01, 798.71,
                            797.58, 797.66, 785.01, 784.96, 785.09]),
    }


# --------------------------------------------------------------------------- #
# Backends                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class EcsCalibration:
    d0: float = 0.0
    d1: float = 0.0
    c_mu: float = 1.0
    c_k: float = 1.0
    c_cp: float = 1.0
    c_w: float = 1.0


class EcsDodecaneBackend:
    """One-fluid ECS on CoolProp n-dodecane, Huber 2009 Table 3 scaling."""

    name = BACKEND_ECS

    def __init__(self, cal: EcsCalibration | None = None):
        import CoolProp
        import CoolProp.CoolProp as CP
        self.CP = CP
        self.coolprop_version = CoolProp.__version__
        self.coolprop_gitrevision = getattr(CoolProp, "__gitrevision__", "")
        self.ref = "n-Dodecane"
        self.AS = CP.AbstractState("HEOS", self.ref)
        P = CP.PropsSI
        self.Tc0 = P("Tcrit", self.ref)
        self.rc0 = P("rhomolar_critical", self.ref)
        self.M0 = P("molar_mass", self.ref)
        self.pc0 = P("pcrit", self.ref)
        self.Ttriple0 = P("Ttriple", self.ref)
        self.Tmax0 = P("Tmax", self.ref)
        self.M = HUBER2009["M_kg_mol"]
        self.f = HUBER2009["Tc_K"] / self.Tc0
        self.h = self.rc0 / (HUBER2009["rho_c_kg_m3"] / self.M)
        self.cal = cal or EcsCalibration()

    def h_eff(self, T):
        c = self.cal
        return self.h * (1.0 + c.d0 + c.d1 * (np.asarray(T) - CALIB_DENSITY_TREF) / 100.0)

    def state(self, T: float, p: float) -> dict[str, float]:
        CP = self.CP
        he = float(self.h_eff(T))
        T0 = T / self.f
        p0 = p * he / self.f
        AS = self.AS
        AS.update(CP.PT_INPUTS, p0, T0)
        rho0 = AS.rhomolar()
        mu0 = AS.viscosity()
        k0 = AS.conductivity()
        cp0 = AS.cpmass()
        w0 = AS.speed_sound()
        c = self.cal
        Fe = np.sqrt(self.f) * he ** (-2.0 / 3.0) * np.sqrt(self.M / self.M0)
        Fl = np.sqrt(self.f) * he ** (-2.0 / 3.0) * np.sqrt(self.M0 / self.M)
        return {
            "rho": self.M * rho0 / he,
            "mu": c.c_mu * mu0 * Fe,
            "k": c.c_k * k0 * Fl,
            "cp": c.c_cp * cp0,
            "w": c.c_w * w0 * np.sqrt(self.f * self.M0 / self.M),
            "T0": T0, "p0": p0,
        }

    def vec(self, key: str, T: Sequence[float], p: Sequence[float]) -> np.ndarray:
        return np.array([self.state(float(a), float(b))[key] for a, b in zip(T, p)])

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "source_class": "derived_interim",
            "label": ("derived_interim (ECS n-dodecane, Huber-2009 constants, "
                      "NIST-calibrated); NOT the Huber 2009 multi-fluid model"),
            "reference_fluid": {
                "name": self.ref, "library": "CoolProp HEOS",
                "coolprop_version": self.coolprop_version,
                "coolprop_gitrevision": self.coolprop_gitrevision,
                "eos": "Lemmon & Huber, Energy & Fuels 18 (2004) 960, doi:10.1021/ef0341062",
                "transport": ("Huber, Laesecke & Perkins, Energy & Fuels 18 (2004) 968, "
                              "doi:10.1021/ef034109e"),
                "Tc0_K": self.Tc0, "rho_c0_mol_m3": self.rc0, "M0_kg_mol": self.M0,
                "pc0_Pa": self.pc0, "Ttriple0_K": self.Ttriple0, "Tmax0_K": self.Tmax0,
            },
            "conformal_constants": {
                "source": "Huber 2009 Table 3, PDF p.4 (surrogate-calculated)",
                "Tc_K": HUBER2009["Tc_K"], "rho_c_kg_m3": HUBER2009["rho_c_kg_m3"],
                "M_kg_mol": self.M, "f": self.f, "h": self.h,
                "conformal_pc_Pa_uncalibrated": self.pc0 * self.f / self.h,
            },
            "formulas": {
                "corresponding_state": "T0 = T/f ; p0 = p*h_eff/f ; rho0 = rho_ref(T0,p0)",
                "density": "rho = M*rho0/h_eff ; h_eff = h*(1 + d0 + d1*(T - 370 K)/100 K)",
                "viscosity": "mu = c_mu * mu_ref(T0,rho0) * f^0.5 * h_eff^(-2/3) * (M/M0)^0.5",
                "conductivity": "k = c_k * k_ref(T0,rho0) * f^0.5 * h_eff^(-2/3) * (M0/M)^0.5",
                "cp": "cp = c_cp * cp_ref,mass(T0,rho0)",
                "speed_of_sound": "w = c_w * w_ref(T0,rho0) * (f*M0/M)^0.5",
            },
            "calibration": self.cal.__dict__.copy(),
        }


class Huber2009RefpropFilesBackend:
    """Target backend: the true Huber 2009 multi-fluid surrogate.

    Needs the REFPROP .FLD/.MIX files for alpha-methyldecalin, 5-methylnonane
    and heptylcyclohexane ("can be obtained from the authors", Huber 2009
    PDF p.3), loaded through teqp (thermodynamics) plus the NISTIR 6650 ECS
    transport (or REFPROP itself), and written redistribution terms for the
    files and derived tables.  It drops into this generator and the same
    table schema with no runtime change.
    """

    name = BACKEND_HUBER

    def __init__(self, *_a, **_k):
        raise NotImplementedError(
            "huber2009_refprop_files: OWNER ACTION -- request the RP-1/RP-2 "
            "surrogate REFPROP fluid (.FLD) and mixture (.MIX) files from the "
            "Huber et al. (2009) authors at NIST Boulder, with written "
            "redistribution terms for the files and for tables derived from "
            "them.  Until then use --backend " + BACKEND_ECS + ".")


# --------------------------------------------------------------------------- #
# Calibration                                                                  #
# --------------------------------------------------------------------------- #
def calibrate(data: Mapping[str, np.ndarray]) -> tuple[EcsCalibration, dict]:
    from scipy.optimize import least_squares

    be = EcsDodecaneBackend()
    report: dict = {}
    # (1) density shape factor (two coefficients)
    def r_rho(x):
        be.cal.d0, be.cal.d1 = x
        return be.vec("rho", data["dens_T"], data["dens_p"]) / data["dens_rho"] - 1.0
    sol = least_squares(r_rho, [0.0, 0.0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    be.cal.d0, be.cal.d1 = map(float, sol.x)
    res = r_rho(sol.x)
    report["density"] = {"data": "Outcalt 2009 Table 2 (measured rows)",
                         "n": int(res.size), "coefficients": {"d0": be.cal.d0, "d1": be.cal.d1},
                         "rms_pct": float(np.sqrt(np.mean(res ** 2)) * 100),
                         "max_abs_pct": float(np.max(np.abs(res)) * 100)}
    # (2) single-coefficient factors (closed-form least squares in log)
    def one_factor(key, T, p, y):
        be_k = be.vec(key, T, p)
        c = float(np.exp(np.mean(np.log(y / be_k))))
        r = c * be_k / y - 1.0
        return c, r
    be.cal.c_mu, r = one_factor("mu", data["visc_T"], data["visc_p"], data["visc_mu"])
    report["viscosity"] = {"data": "Outcalt 2009 Table 4", "n": int(r.size),
                           "coefficients": {"c_mu": be.cal.c_mu},
                           "rms_pct": float(np.sqrt(np.mean(r ** 2)) * 100),
                           "max_abs_pct": float(np.max(np.abs(r)) * 100)}
    sel = data["cond_T"] <= CONDUCTIVITY_FIT_T_MAX
    be.cal.c_k, r = one_factor("k", data["cond_T"][sel], data["cond_p"][sel], data["cond_k"][sel])
    report["conductivity"] = {"data": f"NISTIR 6646 Table 10 lambda_c, Te <= {CONDUCTIVITY_FIT_T_MAX} K",
                              "n": int(r.size), "coefficients": {"c_k": be.cal.c_k},
                              "rms_pct": float(np.sqrt(np.mean(r ** 2)) * 100),
                              "max_abs_pct": float(np.max(np.abs(r)) * 100)}
    be.cal.c_cp, r = one_factor("cp", [SP125_CP["T_K"]], [SP125_CP["p_Pa_assumed"]],
                                np.array([SP125_CP["cp_J_kgK"]]))
    report["cp"] = {"data": "SP-125 PDF p.119 single point (2093.4 J/kg-K at 333.3 K)",
                    "n": 1, "coefficients": {"c_cp": be.cal.c_cp}, "single_point": True}
    be.cal.c_w, r = one_factor("w", data["t1_T"], data["t1_p"], data["t1_w"])
    report["speed_of_sound"] = {"data": "Outcalt 2009 Table 1", "n": int(r.size),
                                "coefficients": {"c_w": be.cal.c_w},
                                "rms_pct": float(np.sqrt(np.mean(r ** 2)) * 100),
                                "max_abs_pct": float(np.max(np.abs(r)) * 100)}
    return be.cal, report


def _stats(model: np.ndarray, meas: np.ndarray) -> dict:
    r = model / meas - 1.0
    return {"n": int(r.size), "rms_pct": float(np.sqrt(np.mean(r ** 2)) * 100),
            "max_abs_pct": float(np.max(np.abs(r)) * 100),
            "mean_pct": float(np.mean(r) * 100)}


def validate(be: EcsDodecaneBackend, data: Mapping[str, np.ndarray]) -> dict:
    """Validation residual tables.  Each entry records whether it is
    independent of the calibration and the gate tolerance applied."""
    H = HUBER2009
    a = be.state(H["anchor_T_K"], H["anchor_p_Pa"])
    out: dict = {}
    anchors = {}
    for key, ref, tol in (("rho", H["anchor_rho_kg_m3"], 0.4), ("mu", H["anchor_mu_Pa_s"], 2.0),
                          ("k", H["anchor_k_W_mK"], 4.0), ("w", H["anchor_w_m_s"], 2.0)):
        dev = (a[key] / ref - 1.0) * 100
        anchors[key] = {"model": a[key], "huber2009": ref, "dev_pct": dev, "tol_pct": tol,
                        "pass": bool(abs(dev) <= tol)}
    out["huber2009_table3_anchors_288.7K"] = {
        "independent": "partly (Huber's surrogate was fitted to the same Outcalt samples)",
        "values": anchors}
    rho_t1 = be.vec("rho", data["t1_T"], data["t1_p"])
    out["outcalt_table1_density"] = {"independent": True, "tol_max_pct": 0.3,
                                     **_stats(rho_t1, data["t1_rho"])}
    out["outcalt_table1_density"]["pass"] = out["outcalt_table1_density"]["max_abs_pct"] <= 0.3
    rho_t2 = be.vec("rho", data["dens_T"], data["dens_p"])
    out["outcalt_table2_density"] = {"independent": False, "tol_max_pct": 0.3,
                                     **_stats(rho_t2, data["dens_rho"])}
    out["outcalt_table2_density"]["pass"] = out["outcalt_table2_density"]["max_abs_pct"] <= 0.3
    rho_t2x = be.vec("rho", data["densx_T"], data["densx_p"])
    out["outcalt_table2_density_extrapolated_0.083MPa"] = {
        "independent": True, "note": "authors' extrapolated values, not measured",
        **_stats(rho_t2x, data["densx_rho"])}
    mu4 = be.vec("mu", data["visc_T"], data["visc_p"])
    out["outcalt_table4_viscosity"] = {"independent": False, "tol_max_pct": 2.0,
                                       **_stats(mu4, data["visc_mu"])}
    out["outcalt_table4_viscosity"]["pass"] = out["outcalt_table4_viscosity"]["max_abs_pct"] <= 2.0
    w1 = be.vec("w", data["t1_T"], data["t1_p"])
    out["outcalt_table1_speed_of_sound"] = {"independent": False, **_stats(w1, data["t1_w"])}
    k10 = be.vec("k", data["cond_T"], data["cond_p"])
    sel = data["cond_T"] <= CONDUCTIVITY_FIT_T_MAX
    out["nistir6646_table10_conductivity_le600K"] = {
        "independent": False, "tol_rms_pct": 5.0, "tol_max_pct": 8.0,
        **_stats(k10[sel], data["cond_k"][sel])}
    s = out["nistir6646_table10_conductivity_le600K"]
    s["pass"] = s["rms_pct"] <= 5.0 and s["max_abs_pct"] <= 8.0
    out["nistir6646_table10_conductivity_650K"] = {
        "independent": True, "note": "decomposition observed at 650 K (NISTIR PDF p.48)",
        **_stats(k10[~sel], data["cond_k"][~sel])}
    # per-isotherm mean deviation (shows the temperature trend)
    iso = {}
    for T0 in (300, 350, 400, 450, 500, 550, 600, 650):
        m = np.abs(data["cond_T"] - T0) < 15
        if m.any():
            iso[str(T0)] = float(np.mean(k10[m] / data["cond_k"][m] - 1.0) * 100)
    out["nistir6646_table10_conductivity_mean_dev_by_isotherm_pct"] = iso
    nu = be.vec("mu", data["n11_T"], data["n11_p"]) / be.vec("rho", data["n11_T"], data["n11_p"])
    out["nistir6646_table11_kinematic_viscosity_other_samples"] = {
        "independent": True, "tol_max_pct": 6.0, **_stats(nu, data["n11_nu"]),
        "per_point_pct": {f"{smp}@{T:.2f}K": float((m / y - 1) * 100)
                          for smp, T, m, y in zip(data["n11_sample"], data["n11_T"], nu,
                                                  data["n11_nu"])}}
    s = out["nistir6646_table11_kinematic_viscosity_other_samples"]
    s["pass"] = s["max_abs_pct"] <= 6.0
    er = (be.vec("mu", data["n12_T"], data["n12_p"]) * be.vec("rho", data["n12_T"], data["n12_p"]))
    hot = data["n12_T"] > 350
    out["nistir6646_table12_eta_rho_original_sample_400K"] = {
        "independent": True, "tol_max_pct": 12.0,
        "note": "original sample is atypical (~8 % low viscosity, NISTIR p.66)",
        **_stats(er[hot], data["n12_etarho"][hot])}
    s = out["nistir6646_table12_eta_rho_original_sample_400K"]
    s["pass"] = s["max_abs_pct"] <= 12.0
    out["nistir6646_table12_eta_rho_original_sample_296K"] = {
        "independent": True, "note": "atypical sample; report only",
        **_stats(er[~hot], data["n12_etarho"][~hot])}
    rho8 = be.vec("rho", data["n8_T"], data["n8_p"])
    out["nistir6646_table8_density_original_sample"] = {
        "independent": True, "note": "atypical sample; report only", **_stats(rho8, data["n8_rho"])}
    cp = be.state(SP125_CP["T_K"], SP125_CP["p_Pa_assumed"])["cp"]
    out["sp125_cp_point"] = {"independent": False, "single_point": True,
                             "model": cp, "sp125": SP125_CP["cp_J_kgK"],
                             "dev_pct": (cp / SP125_CP["cp_J_kgK"] - 1) * 100, "tol_pct": 5.0,
                             "pass": abs(cp / SP125_CP["cp_J_kgK"] - 1) * 100 <= 5.0,
                             "spread_2.3_to_20MPa": [be.state(SP125_CP["T_K"], 2.3e6)["cp"],
                                                     be.state(SP125_CP["T_K"], 20e6)["cp"]]}
    mu_b = be.state(SP125_MU["T_K"], 101325.0)["mu"]
    mu_w = be.state(SP125_MU["T_wall_K"], 5.0e6)["mu"]
    out["sp125_viscosity_sample_values_report_only"] = {
        "independent": True,
        "note": ("SP-125 PDF p.119 sample-calculation values (no source given); "
                 "Outcalt 2009 measurements supersede them"),
        "mu_333K_model": mu_b, "mu_333K_sp125": SP125_MU["mu_Pa_s"],
        "mu_556K_5MPa_model": mu_w, "mu_556K_sp125": SP125_MU["mu_wall_Pa_s"]}
    # Monotonicity at fixed p.  Density falls with T over the whole table.
    # Viscosity falls with T on the liquid-like side only: beyond the
    # pseudo-critical (Widom) temperature at low pressure the fluid is
    # gas-like and its viscosity RISES with T (kinetic-theory behaviour), so
    # the viscosity check covers T <= MU_MONOTONE_T_MAX (below the 2.3 MPa
    # pseudo-critical temperature, ~683 K) and the gas-like minimum is reported.
    Ts = np.linspace(TABLE_T_MIN, TABLE_T_MAX, 107)
    mono = {}
    for p in (2.3e6, 3e6, 5e6, 10e6, 20e6):
        rr = be.vec("rho", Ts, np.full_like(Ts, p))
        mm = be.vec("mu", Ts, np.full_like(Ts, p))
        liq = Ts <= MU_MONOTONE_T_MAX
        mono[f"{p/1e6:g}MPa"] = {
            "rho_decreasing": bool(np.all(np.diff(rr) < 0)),
            "mu_decreasing": bool(np.all(np.diff(mm[liq]) < 0)),
            "mu_minimum_T_K": float(Ts[int(np.argmin(mm))])}
    out["monotonicity"] = mono
    out["monotonicity_pass"] = all(v["rho_decreasing"] and v["mu_decreasing"]
                                   for v in mono.values())
    return out


# --------------------------------------------------------------------------- #
# Table + hold-out gate                                                        #
# --------------------------------------------------------------------------- #
# Temperature node spacing, piecewise uniform: (T_start, T_end, dT) [K].
# Numerical-method choice set by the hold-out gate (grid study,
# builds/ibr54/coolant/grid_study*.py): the pseudo-critical (Widom) ridge of
# the calibrated surrogate runs from ~683 K at 2.3 MPa to ~756 K at 5 MPa, where
# cp peaks at 13.2 kJ/(kg K) (2.3 MPa); 10 K spacing elsewhere, 5 K below
# 350 K (viscosity curvature), 0.25 K across the ridge foot at 660-700 K.
DEFAULT_T_SPEC = ((270.0, 350.0, 5.0), (350.0, 550.0, 10.0), (550.0, 640.0, 2.0),
                  (640.0, 660.0, 1.0), (660.0, 700.0, 0.25), (700.0, 740.0, 0.5),
                  (740.0, 800.0, 1.0))
# Pressure nodes: ln p clustered toward the 2.3 MPa floor (near-critical) by
# u**gamma on a uniform u in [0, 1].
DEFAULT_N_P = 48
DEFAULT_P_GAMMA = 2.2


def parse_T_spec(text: str) -> tuple[tuple[float, float, float], ...]:
    """'270:350:5,350:550:10,...' -> ((270, 350, 5), (350, 550, 10), ...)."""
    out = []
    for part in text.split(","):
        a, b, d = (float(v) for v in part.split(":"))
        out.append((a, b, d))
    return tuple(out)


def table_nodes(T_spec=DEFAULT_T_SPEC, n_p: int = DEFAULT_N_P,
                p_gamma: float = DEFAULT_P_GAMMA) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-uniform temperature nodes and ln-p nodes clustered toward the
    pressure floor.  Numerical-method choice, refined by the hold-out gate."""
    pieces = []
    for a, b, d in T_spec:
        n = int(round((b - a) / d))
        if n < 1 or abs(a + n * d - b) > 1e-9 * max(1.0, b):
            raise ValueError(f"T spec piece {(a, b, d)} is not an integer number of steps")
        pieces.append(np.linspace(a, b, n + 1))
    T = np.unique(np.round(np.concatenate(pieces), 9))
    if T[0] != TABLE_T_MIN or T[-1] != TABLE_T_MAX:
        raise ValueError(f"T spec must span {TABLE_T_MIN}-{TABLE_T_MAX} K")
    u = (np.arange(n_p) / (n_p - 1)) ** p_gamma
    p = np.exp(np.log(TABLE_P_MIN) + u * np.log(TABLE_P_MAX / TABLE_P_MIN))
    p[0], p[-1] = TABLE_P_MIN, TABLE_P_MAX
    return T, p


def evaluate_grid(be, T: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    out = {k: np.empty((T.size, p.size)) for k in FIELDS}
    for i, Ti in enumerate(T):
        for j, pj in enumerate(p):
            s = be.state(float(Ti), float(pj))
            for k in FIELDS:
                out[k][i, j] = s[k]
    for k, v in out.items():
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            raise RuntimeError(f"backend produced non-finite/non-positive {k}")
    return out


def interpolant(T, p, fields, method: str):
    """Mirror of the runtime TensorSpline2D: x = T, y = ln p, log fields.

    ``not_a_knot``: scipy RectBivariateSpline(kx=ky=3, s=0) -- the FITPACK
    interpolating bicubic, i.e. the tensor not-a-knot spline; it reproduces
    the runtime spline to ~1e-14 relative at the hold-out points.  (scipy's
    RegularGridInterpolator(method='cubic') does NOT: it gave up to 20x larger
    hold-out errors on this grid, so it is not used as the mirror.)
    ``pchip``: the runtime uses zero-twist bicubic Hermite patches with
    Fritsch-Carlson partials; scipy RGI 'pchip' is only an approximate mirror.
    """
    lp = np.log(p)
    logs = {k: np.log(fields[k]) for k in FIELDS}
    if method == "not_a_knot":
        from scipy.interpolate import RectBivariateSpline
        splines = [RectBivariateSpline(T, lp, logs[k], kx=3, ky=3, s=0) for k in FIELDS]

        def ev(Tq, pq):
            lq = np.log(pq)
            return np.exp(np.column_stack([s_.ev(Tq, lq) for s_ in splines]))
        return ev
    from scipy.interpolate import RegularGridInterpolator
    rgi = RegularGridInterpolator((T, lp), np.stack([logs[k] for k in FIELDS], axis=-1),
                                  method="pchip")

    def ev(Tq, pq):
        return np.exp(rgi(np.column_stack([Tq, np.log(pq)])))
    return ev


def holdout(be, T, p, fields, method, n=600, seed=20261214):
    rng = np.random.default_rng(seed)
    # strictly inside cells (never on nodes): uniform in each random cell
    i = rng.integers(0, T.size - 1, n)
    j = rng.integers(0, p.size - 1, n)
    u = rng.uniform(0.1, 0.9, n)
    v = rng.uniform(0.1, 0.9, n)
    Tq = T[i] + u * (T[i + 1] - T[i])
    lpq = np.log(p[j]) + v * (np.log(p[j + 1]) - np.log(p[j]))
    pq = np.exp(lpq)
    truth = np.array([[be.state(float(a), float(b))[k] for k in FIELDS] for a, b in zip(Tq, pq)])
    pred = interpolant(T, p, fields, method)(Tq, pq)
    rel = np.abs(pred / truth - 1.0)
    stats = {k: {"max": float(rel[:, n_].max()), "rms": float(np.sqrt(np.mean(rel[:, n_] ** 2))),
                 "argmax_T_K": float(Tq[np.argmax(rel[:, n_])]),
                 "argmax_p_Pa": float(pq[np.argmax(rel[:, n_])])}
             for n_, k in enumerate(FIELDS)}
    return Tq, pq, truth, stats


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover - provenance only
        return "unknown"


def _git_dirty(path: Path) -> bool:
    try:
        out = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain", str(path)],
                             cwd=REPO, capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:  # pragma: no cover
        return True


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=BACKEND_ECS, choices=[BACKEND_ECS, BACKEND_HUBER])
    ap.add_argument("--out-dir", default=str(REPO / "src/lrekit/data/coolant_tables"))
    ap.add_argument("--T-spec", default=",".join(f"{a:g}:{b:g}:{d:g}"
                                                 for a, b, d in DEFAULT_T_SPEC),
                    help="piecewise-uniform T spacing 'T0:T1:dT,...' [K]")
    ap.add_argument("--n-p", type=int, default=DEFAULT_N_P, help="ln p nodes 2.3-20 MPa")
    ap.add_argument("--p-gamma", type=float, default=DEFAULT_P_GAMMA,
                    help="ln p clustering exponent toward the 2.3 MPa floor")
    ap.add_argument("--method", default="not_a_knot", choices=["not_a_knot", "pchip"])
    ap.add_argument("--holdout-n", type=int, default=1000)
    ap.add_argument("--holdout-tol", type=float, default=1e-3)
    ap.add_argument("--dry-run", action="store_true", help="gate only; write nothing")
    args = ap.parse_args(argv)

    if args.backend == BACKEND_HUBER:
        Huber2009RefpropFilesBackend()  # raises with the owner-action note
    if args.holdout_n < 400:
        raise SystemExit("hold-out gate needs >= 400 points")

    import scipy
    data = load_reference_data()
    cal, cal_report = calibrate(data)
    be = EcsDodecaneBackend(cal)
    val = validate(be, data)
    gates = {k: v.get("pass") for k, v in val.items()
             if isinstance(v, dict) and "pass" in v}
    gates["huber_anchors"] = all(v["pass"] for v in
                                 val["huber2009_table3_anchors_288.7K"]["values"].values())
    gates["monotonicity"] = val["monotonicity_pass"]
    print(json.dumps({"calibration": cal_report, "gates": gates}, indent=1))

    T, p = table_nodes(parse_T_spec(args.T_spec), args.n_p, args.p_gamma)
    fields = evaluate_grid(be, T, p)
    Tq, pq, truth, ho = holdout(be, T, p, fields, args.method, n=args.holdout_n)
    print(json.dumps({"grid": [int(T.size), int(p.size)], "holdout": ho}, indent=1))
    ho_pass = all(v["max"] <= args.holdout_tol for v in ho.values())
    failed = [k for k, v in gates.items() if not v]
    if not ho_pass:
        failed.append("holdout")
    if failed:
        print("REFUSING TO WRITE: gate failures:", failed, file=sys.stderr)
        return 2
    if args.dry_run:
        print("dry run: gates pass, nothing written")
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"T_grid": T, "p_grid": p, **{k: fields[k] for k in FIELDS},
              "holdout_T": Tq, "holdout_p": pq,
              **{f"holdout_{k}": truth[:, n] for n, k in enumerate(FIELDS)},
              "field_names": np.array(FIELDS)}
    content = ctab.coolant_table_digest(arrays)
    script = Path(__file__).resolve()
    meta = {
        "schema": SCHEMA, "table_id": TABLE_ID, "coolant": "rp1",
        "content_sha256": content,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "generator": {"script": str(script.relative_to(REPO)), "sha256": ctab.file_sha256(script),
                      "git_commit": _git_commit(), "script_uncommitted": _git_dirty(script),
                      "argv": list(argv) if argv is not None else sys.argv[1:],
                      "python": platform.python_version(), "numpy": np.__version__,
                      "scipy": scipy.__version__},
        "model": be.describe(),
        "source_class": "derived_interim",
        "label": be.describe()["label"],
        "units": UNITS,
        "axes": {"x": {"name": "T", "unit": "K", "transform": "identity",
                       "min": float(T[0]), "max": float(T[-1]), "n": int(T.size),
                       "spacing_spec": args.T_spec},
                 "y": {"name": "p", "unit": "Pa", "transform": "log",
                       "min": float(p[0]), "max": float(p[-1]), "n": int(p.size),
                       "spacing": f"ln p = ln p_min + u**{args.p_gamma:g} ln(p_max/p_min), "
                                  f"u uniform on [0,1], {args.n_p} nodes"}},
        "fields": list(FIELDS),
        "field_transforms": {k: "log" for k in FIELDS},
        "interpolant": {"method": args.method,
                        "description": ("tensor-product not-a-knot cubic spline (C2) in "
                                        "(T, ln p) on log fields; hold-out mirror = scipy "
                                        "RectBivariateSpline(kx=ky=3, s=0)")},
        "holdout_gate": {"n": int(Tq.size), "seed": 20261214, "tol_rel_max": args.holdout_tol,
                         "per_field": ho, "pass": ho_pass,
                         "points": "stored in the npz as holdout_* (backend truth)"},
        "domain_policy": {
            "pressure_floor_reason": ("single-phase supercritical branch: p >= 2.3 MPa > "
                                      "Huber 2009 pc 2.21 MPa (Table 3, PDF p.4); the "
                                      "calibrated ECS critical pressure is lower still"),
            "conformal_pc_Pa_calibrated": be.pc0 * be.f / float(be.h_eff(HUBER2009["Tc_K"])),
            "huber2009_estimated_validity": HUBER2009["estimated_validity"],
            "reference_fluid_limits": {
                "T_table_min_maps_to_T0_K": TABLE_T_MIN / be.f,
                "reference_triple_point_K": be.Ttriple0,
                "T_table_max_maps_to_T0_K": TABLE_T_MAX / be.f,
                "reference_Tmax_K": be.Tmax0,
                "note": ("T below 271.2 K and above 720 K evaluate the n-dodecane "
                         "reference outside its stated EOS range (extrapolated)")},
        },
        "measured_envelope": {
            "rho": {"T_K": [270.0, 470.0], "p_Pa": [0.083e6, 40.0e6],
                    "source": "Outcalt 2009 Tables 1-2"},
            "mu": {"T_K": [293.38, 373.15], "p_Pa": [0.083e6, 0.083e6],
                   "source": "Outcalt 2009 Table 4 (pressure effect: NISTIR 6646 T12, atypical sample, 295-400 K to 68 MPa)"},
            "k": {"T_K": [300.0, 600.0], "p_Pa": [0.5e6, 70.0e6],
                  "source": "NISTIR 6646 Table 10 (atypical sample); 650 K isotherm decomposed"},
            "cp": {"T_K": [333.3, 333.3], "p_Pa": None,
                   "source": "SP-125 PDF p.119 single point; no public measured RP-1 cp"},
            "w": {"T_K": [278.15, 343.15], "p_Pa": [0.083e6, 0.083e6],
                  "source": "Outcalt 2009 Table 1"},
        },
        "calibration_report": cal_report,
        "validation": val,
        "literature": {"huber2009": HUBER2009, "sp125_cp": SP125_CP},
    }
    npz_path = out_dir / f"{TABLE_ID}.npz"
    np.savez(npz_path, metadata_json=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    json_path = out_dir / f"{TABLE_ID}.json"
    json_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    catalog = {
        "schema": ctab.COOLANT_CATALOG_SCHEMA,
        "tables": {
            "rp1": {"file": npz_path.name, "metadata": json_path.name,
                    "table_id": TABLE_ID, "schema": SCHEMA,
                    "content_sha256": content, "file_sha256": ctab.file_sha256(npz_path),
                    "source_class": "derived_interim", "label": meta["label"],
                    "domain": {"T_K": [float(T[0]), float(T[-1])],
                               "p_Pa": [float(p[0]), float(p[-1])]}},
        },
    }
    (out_dir / "catalog_v1.json").write_text(json.dumps(catalog, indent=1, sort_keys=True) + "\n")
    print("wrote", npz_path, "content", content[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
