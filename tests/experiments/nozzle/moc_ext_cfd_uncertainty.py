"""CFDX uncertainty (rev2 work package B2): Celik GCI with explicit admissibility states,
order evidence, stationarity, iterative error, uncertainty ledger and the rev2.1
pre-registered agreement classifier.

Opt-in research code; not imported by any library or default solver path.

Celik, Ghia, Roache, Freitas, Coleman, Raad (2008), J. Fluids Eng. 130, 078001,
propulsion_texts/procedure-for-estimation-and-reporting-of-uncertainty-due-to-dis-2008.pdf
(sha256 023580bbe990d03ffc827d3be3b26bc89f238b5c30844a00495c137d372616fa):
Eq. 2 on PDF p.1 (printed 078001-1); Eqs. 3a-3c, 4-7 and Table 1 on PDF p.2 (078001-2);
Eq. A1 on PDF p.3 (078001-3); Eqs. A2-A3 and the |lambda| < 2 limiter on PDF p.4 (078001-4).
The admissibility window, factors, floors, caps and classifier are project policy
(revision_spec.preregistered_policy, version rev2.1), frozen here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from types import MappingProxyType

AVAILABLE = "AVAILABLE"
UNAVAILABLE_NONFINITE = "UNAVAILABLE_NONFINITE"
UNAVAILABLE_ZERO_DIFFERENCE = "UNAVAILABLE_ZERO_DIFFERENCE"
UNAVAILABLE_OSCILLATORY = "UNAVAILABLE_OSCILLATORY"
UNAVAILABLE_NONCONVERGENT = "UNAVAILABLE_NONCONVERGENT"
UNAVAILABLE_ORDER_OUTSIDE_WINDOW = "UNAVAILABLE_ORDER_OUTSIDE_WINDOW"
UNAVAILABLE_ITERATIVE_CONTAMINATION = "UNAVAILABLE_ITERATIVE_CONTAMINATION"
UNAVAILABLE_NEAR_ZERO_REFERENCE = "UNAVAILABLE_NEAR_ZERO_REFERENCE"
STATES = (AVAILABLE, UNAVAILABLE_NONFINITE, UNAVAILABLE_ZERO_DIFFERENCE, UNAVAILABLE_OSCILLATORY,
          UNAVAILABLE_NONCONVERGENT, UNAVAILABLE_ORDER_OUTSIDE_WINDOW, UNAVAILABLE_ITERATIVE_CONTAMINATION,
          UNAVAILABLE_NEAR_ZERO_REFERENCE)
AGREE = "AGREE_WITHIN_NUMERICAL"
DISAGREE = "DISAGREE"
UNDETERMINED = "UNDETERMINED"
PASS, FAIL, UNAVAILABLE = "PASS", "FAIL", "UNAVAILABLE"
FLOOR_FACTOR = {"moc": 1e-10, "cfd": 1e-9}
P_ROOT_MAX = 10.0
LAMBDA_ROUNDOFF_GUARD = 1e-9
POLICY_VERSION = "rev2.1"
POLICY_SOURCE = "builds/moc_extensions_plan_2026-11-21/rev2/opus_a/revision_spec.json#preregistered_policy"
CAP_KEY = {"cf_vac": "cf_rel", "mdot": "mdot_rel", "c_d": "c_d_rel", "cf_over_cd": "cf_over_cd_rel",
           "exit_mbar": "mach_abs", "mach_sample": "mach_abs", "theta_deg_sample": "theta_deg_abs",
           "p_over_p0_sample": "p_over_p0_abs", "sonic_x_over_rt": None}

_POLICY_LITERAL = {
    'id': 'preregistered_policy_rev2',
    'fixed_before_any_cfd_data': True,
    'gci': {'fs_three_or_more_grids': 1.25,
            'observed_order_window': [1.0, 2.5],
            'nominal_formal_order': 2,
            'min_abs_difference_over_iteration_error': 10.0,
            'max_iteration_error_over_e21': 0.1,
            'lambda_limiter': 2.0,
            'order_stability_max_dp': 0.5,
            'relative_forms_require_reference_scale': True,
            'basis': 'Celik 2008 PDF pp.1-4 for the procedure; the window, factors and stability bound are project '
                     'policy',
            'nonconvergence_rule': 'Signed Celik Eq.3 fixed point: solve p ln r21 = ln|e32/e21| + q(p), q(p) = '
                                   'ln((r21^p - s)/(r32^p - s)), s = sign(e32/e21), without the outer absolute value of '
                                   'Eq.3a; UNAVAILABLE_NONCONVERGENT if the root is <= 0 or no root exists in (0, 10]. '
                                   'For constant r this is the ratio test e32/e21 in (0, 1]. For non-constant r a ratio '
                                   'below 1 can be convergent (r21 2, r32 1.3, p 1.5 gives 0.746; critic_checks.json). '
                                   "Celik's absolute-value p is reported alongside.",
            'agree_order_evidence': 'AGREE needs, for each GCI term in the band (U_CFD and U_MOC): either at least four '
                                    'levels with every overlapping triplet AVAILABLE and |dp| <= 0.5 between them, or '
                                    'exactly three levels with |p_obs - p_formal| <= 0.5 (p_formal = '
                                    'nominal_formal_order = 2). Otherwise the GCI is reported and the verdict is '
                                    'UNDETERMINED. Observables without a cap can never be AGREE. DISAGREE is not a pass '
                                    'and is unaffected.',
            'observables': {'cf_vac': {'normalisation': 'p0 A*_wedge',
                                       'forms': 'absolute and relative',
                                       'reference_scale': 0.1,
                                       'floor_scale': 1.0,
                                       'cap': '1e-3 relative (existing)'},
                            'mdot': {'normalisation': 'mdot_1d_ideal',
                                     'forms': 'absolute and relative',
                                     'reference_scale': 0.1,
                                     'floor_scale': 1.0,
                                     'cap': '1e-3 relative (new, project policy)'},
                            'c_d': {'normalisation': 'none',
                                    'forms': 'absolute and relative',
                                    'reference_scale': 0.1,
                                    'floor_scale': 1.0,
                                    'cap': '1e-3 relative (new, project policy)'},
                            'cf_over_cd': {'normalisation': 'none',
                                           'forms': 'absolute and relative',
                                           'reference_scale': 0.1,
                                           'floor_scale': 1.0,
                                           'cap': '1e-3 relative (new, project policy)'},
                            'exit_mbar': {'normalisation': 'none',
                                          'forms': 'absolute (relative reported)',
                                          'reference_scale': 0.1,
                                          'floor_scale': 1.0,
                                          'cap': '5e-3 absolute (existing Mach cap)'},
                            'mach_sample': {'normalisation': 'none',
                                            'forms': 'absolute (relative reported)',
                                            'reference_scale': 0.1,
                                            'floor_scale': 1.0,
                                            'cap': '5e-3 absolute (existing)'},
                            'theta_deg_sample': {'normalisation': 'deg',
                                                 'forms': 'absolute only',
                                                 'reference_scale': None,
                                                 'floor_scale': 1.0,
                                                 'cap': '0.05 deg absolute (existing)'},
                            'p_over_p0_sample': {'normalisation': 'p0',
                                                 'forms': 'absolute (relative reported)',
                                                 'reference_scale': 0.001,
                                                 'floor_scale': 0.01,
                                                 'cap': '1e-3 absolute (existing)'},
                            'sonic_x_over_rt': {'normalisation': 'R_t',
                                                'forms': 'absolute only',
                                                'reference_scale': None,
                                                'floor_scale': 1.0,
                                                'cap': None}},
            'floors': '|e21| and |e32| must be >= max(10 x iteration error, floor), floor = 1e-10 (MOC ladders) or 1e-9 '
                      '(CFD; E13 writePrecision 15, line 426) times max(|f1|, floor_scale); below it the estimate is '
                      'UNAVAILABLE_ZERO_DIFFERENCE',
            'relative_forms': 'relative forms are UNAVAILABLE_NEAR_ZERO_REFERENCE when |f1| < reference_scale; an '
                              'observable with reference_scale null has no relative form',
            'iteration_error_source': 'CFD: Celik A1-A3 on sampled histories (project adaptation); MOC ladders: the '
                                      'harness unit-process corrector tolerance, read from code and recorded'},
    'agreement': {'combination': 'root-sum-square of commensurate admissible GCI-type terms only (U_CFD, U_MOC)',
                  'cap': {'mach_abs': 0.005,
                          'theta_deg_abs': 0.05,
                          'p_over_p0_abs': 0.001,
                          'cf_rel': 0.001,
                          'source': 'src/lrekit/components/nozzle/solvers/variational.py RaoFieldConvergenceTolerances '
                                    '(existing policy)',
                          'mdot_rel': 0.001,
                          'c_d_rel': 0.001,
                          'cf_over_cd_rel': 0.001,
                          'note': 'mdot, C_D and C_F/C_D caps are new project policy (tightening: previously no cap); '
                                  'observables without a cap cannot be AGREE'},
                  'classes': ['AGREE_WITHIN_NUMERICAL', 'DISAGREE', 'UNDETERMINED'],
                  'never_added_to_band': ['starting-model term',
                                          'geometry/faceting',
                                          'wedge angle',
                                          'inflow-data interpolation',
                                          't19 two-level difference'],
                  'order_evidence': 'see gci.agree_order_evidence'},
    'shock_sensor': {'criterion': 'signed M_n >= 1 and |grad p| Rt/p0 >= tau',
                     'tau0': 0.05,
                     'tau_family': [0.025, 0.05, 0.1],
                     'note': 'tau0 is the rev1 PROPOSED value, kept as a reported family, not a calibrated constant'},
    'k0_cd': {'rule': '|C_D,start(64) - C_D,ref| <= |T3(gamma,R)| + 3|C_D,start(64) - C_D,start(48)|; C_D <= 1 '
                      'necessary',
              'T3_gamma1p23_R1p5': 0.0007934,
              'Eq14_gamma1p23_R1p5': 0.9944269,
              'Eq13_gamma1p23_R1p5': 0.9884749,
              'basis': 'Kliegel-Levine PDF p.3 (printed 1377); last-term rule is project policy'},
    'version': 'rev2.1 (2026-11-21, after critic_rev2; fixed before any CFD data; may be tightened, never enlarged)',
    'stationarity': {'mass_imbalance': 'time average over the last flow-through window [t_end - T_ft, t_end] of '
                                       '|mdot_in,raw + mdot_out,raw| / |mdot_out,raw| < 1e-4 (raw patchFlowRate values, '
                                       'outward S_f)',
                     'cf_drift': 'max over the surface-output times in the last flow-through window of |C_F,vac(t) - '
                                 'C_F,vac(t_end)| / |C_F,vac(t_end)| < 1e-5 (at least as strict as the end-point '
                                 'change)',
                     'T_ft': 'integral of dx/u along the Q1D state of the case geometry (B1 item 4); L/U_exit also '
                             'reported',
                     'role': 'necessary conditions for every CFD1 family case (CFD1a, CFD1b, CFD1c, CFD1k); they do not '
                             'replace the per-observable rules (iteration error <= 0.1|e21|, |e| >= 10x iteration '
                             'error, extended-run check)',
                     'failure': 'a case that fails either condition makes every GCI that uses it '
                                'UNAVAILABLE_ITERATIVE_CONTAMINATION',
                     'source': "values unchanged from rev1 10_cfd.tex:47 ('declared thresholds') and E13 "
                               'moc_ext_e13_write_shockfluid_case.py:1077-1079, 1207-1208 (1e-4, 1e-5)'},
    't1b_budget': {'version': 'rev2.1',
                   'fixed': '2026-11-21, before any CFD1c data exist; may be tightened, never enlarged',
                   'rule': 'for each budgeted quantity q: PASS iff the CFD1c GCI of q is AVAILABLE with the order '
                           'evidence of gci.agree_order_evidence and |q_KL(gamma*) - q_CFD1c| + U_CFD(q) <= B(q); T1b '
                           'passes only if every q passes',
                   'budgets': {'C_D': '1.0e-3 absolute',
                               'C_F,vac': '1.0e-3 relative',
                               'C_F/C_D': '1.0e-3 relative',
                               'start-line Mach (every start-line point)': '5e-3 absolute',
                               'start-line flow angle': '0.05 deg absolute',
                               'start-line p/p0': '1e-3 absolute',
                               'sonic-line axial position on the axis and at the wall': '0.01 R_t absolute'},
                   'basis': 'C_F, C_F/C_D and the state budgets equal the existing RaoFieldConvergenceTolerances caps; '
                            'C_D 1e-3 is close to |T3| = 7.93e-4 (gamma 1.23, R 1.5) and below the Eq.13-14 spread '
                            '5.95e-3; the sonic-line value is project policy with no source',
                   'undetermined': 'an UNAVAILABLE CFD1c GCI, a failed stationarity gate, a missing CFD1c family '
                                   '(janaf_fullconv UNAVAILABLE or not run) or a failed CFD0 dry run makes T1b '
                                   'UNDETERMINED; KL(gamma*) stays PROVISIONAL',
                   'calibrated_domain': 'admission holds only for the (gamma*, R_u/R_t, mixture, T0 range, NASA-7 set '
                                        'sha256) of the passing CFD1c cases; outside it KL(gamma*) is PROVISIONAL',
                   'diagnostic_only': 'the variable-gas increment (KL(gamma*) - CFD1c) - (KL(gamma) - CFD1k analog) is '
                                      'reported, not used for admission'},
    'cfd1a_matching': {'plane_level': 'the MOC level L* that supplies the inflow plane is (n_start, dtheta_kernel_deg) '
                                      '= (128, 0.03125) if its R2-D6 status is PASS, else (64, 0.0625) if PASS; '
                                      'otherwise nozzleB_matched is UNAVAILABLE',
                       'option_A': 'R2-D7 restart ladder PASS: the compared MOC value is the forward restart from the '
                                   'same plane file at the finest admissible restart level, and U_MOC is the '
                                   'restart-ladder GCI (plane data held fixed)',
                       'option_B': 'no admissible restart ladder: the compared MOC value is the exit functional of the '
                                   'level-L* net itself; the D5 fixed-wall GCI is reported, and the verdict is '
                                   'UNDETERMINED, never AGREE',
                       'reason': 'MOC error upstream of x_s is shared by the plane and the compared value and cancels '
                                 'in |MOC - CFD|; a start-line-to-exit ladder that varies n_start includes it and is '
                                 'not commensurate',
                       'consequence': 'CFD1a cannot detect start-line or kernel error; those are assessed only by CFD1k '
                                      '(model assessment, no pass band) and K0'},
    'n2_floors': 'the N2 residual tolerance and conditioning floor are fixed numerically in a versioned '
                 'pre-registration file before any N2 test runs and never changed after data exist',
}


def _freeze(obj):
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def thaw(obj):
    if isinstance(obj, (dict, MappingProxyType)):
        return {k: thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [thaw(v) for v in obj]
    return obj


PREREGISTERED_POLICY_REV2 = _freeze(_POLICY_LITERAL)
del _POLICY_LITERAL


def policy_sha256(policy=PREREGISTERED_POLICY_REV2) -> str:
    text = json.dumps(thaw(policy), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


POLICY_SHA256 = policy_sha256()


def _threshold_from_text(text: str) -> float:
    m = re.search(r"<\s*([0-9.]+e-?[0-9]+)", text)
    if not m:
        raise ValueError(f"no '< value' threshold in policy text: {text!r}")
    return float(m.group(1))


def stationarity_thresholds(policy=PREREGISTERED_POLICY_REV2) -> dict:
    st = policy["stationarity"]
    return {"mass_imbalance_max": _threshold_from_text(st["mass_imbalance"]),
            "cf_drift_max": _threshold_from_text(st["cf_drift"])}


def observable_rules(observable: str, policy=PREREGISTERED_POLICY_REV2) -> dict:
    obs = policy["gci"]["observables"][observable]
    key = CAP_KEY[observable]
    cap = None if key is None else float(policy["agreement"]["cap"][key])
    kind = None if key is None else ("rel" if key.endswith("_rel") else "abs")
    return {"observable": observable, "reference_scale": obs["reference_scale"], "floor_scale": obs["floor_scale"],
            "cap": cap, "cap_kind": kind, "cap_key": key, "cap_text": obs["cap"], "forms": obs["forms"]}


# --------------------------------------------------------------------------- Celik GCI
def _finite(*xs) -> bool:
    try:
        return all(math.isfinite(float(x)) for x in xs)
    except (TypeError, ValueError):
        return False


def signed_residual(p, e21, e32, r21, r32):
    s = 1.0 if e32 / e21 > 0 else -1.0
    return p * math.log(r21) - math.log(abs(e32 / e21)) - math.log((r21 ** p - s) / (r32 ** p - s))


def signed_observed_order(e21, e32, r21, r32, p_max=P_ROOT_MAX):
    """Root of Celik Eq.3 without the outer absolute value (policy nonconvergence_rule), s = +1 only.

    g(p) = p ln r21 - ln(e32/e21) - ln((r21^p - 1)/(r32^p - 1)) is non-decreasing in p for p > 0,
    so the root is unique; returns (p or None, reason)."""
    ratio = e32 / e21
    if not ratio > 0:
        return None, "oscillatory (e32/e21 <= 0): signed rule not applied"
    lr21, lr32 = math.log(r21), math.log(r32)

    def g(p):
        if p == 0.0:
            return -math.log(ratio) - math.log(lr21 / lr32)
        return p * lr21 - math.log(ratio) - math.log(math.expm1(p * lr21) / math.expm1(p * lr32))

    g0 = g(0.0)
    if g0 >= 0.0:
        return None, f"signed root <= 0 (g(0+) = {g0:.6g} >= 0)"
    if g(p_max) < 0.0:
        return None, f"no signed root in (0, {p_max:g}]"
    a, b = 0.0, p_max
    for _ in range(200):
        m = 0.5 * (a + b)
        if g(m) < 0.0:
            a = m
        else:
            b = m
        if b - a <= 4e-16 * max(1.0, b):
            break
    return 0.5 * (a + b), "signed root in (0, %g]" % p_max


def celik_abs_order(e21, e32, r21, r32, it=1000, tol=1e-14):
    """Celik Eq.3a-3c as printed (outer absolute value), fixed-point iteration from the first term."""
    s = 1.0 if e32 / e21 > 0 else -1.0
    lr21 = math.log(r21)
    p = abs(math.log(abs(e32 / e21))) / lr21
    converged = False
    for _ in range(it):
        try:
            q = math.log((r21 ** p - s) / (r32 ** p - s))
        except (ValueError, ZeroDivisionError, OverflowError):
            return {"p": None, "converged": False, "iterations": _}
        pn = abs(math.log(abs(e32 / e21)) + q) / lr21
        if abs(pn - p) <= tol * max(1.0, abs(pn)):
            p, converged = pn, True
            break
        p = pn
    return {"p": p, "converged": converged}


def _iteration_error_value(iteration_error):
    if iteration_error is None:
        return None, "iteration error not supplied"
    items = iteration_error if isinstance(iteration_error, (list, tuple)) else [iteration_error]
    vals = []
    for it in items:
        if isinstance(it, (dict, MappingProxyType)):
            if it.get("status") != AVAILABLE:
                return None, f"iteration error {it.get('status')}: {it.get('reason')}"
            it = it["iteration_error"]
        if not _finite(it) or float(it) < 0.0:
            return None, f"iteration error not finite and >= 0: {it!r}"
        vals.append(float(it))
    return max(vals), "max over levels"


def _stationarity_problem(stationarity, n):
    if stationarity is None:
        return "stationarity gate evidence not supplied for a CFD GCI"
    items = stationarity if isinstance(stationarity, (list, tuple)) else [stationarity]
    if len(items) != n:
        return f"stationarity evidence for {len(items)} cases, GCI uses {n}"
    for k, it in enumerate(items):
        st = it.get("status") if isinstance(it, (dict, MappingProxyType)) else it
        if st != PASS:
            return f"case {k + 1} stationarity {st}"
    return None


def celik_gci(f, h, *, observable=None, source, iteration_error, stationarity=None,
              policy=PREREGISTERED_POLICY_REV2, reference_scale=None, floor_scale=None):
    """Celik 2008 GCI for f = (f1, f2, f3) on h1 < h2 < h3 (fine to coarse) with rev2.1 admissibility.

    observable: a key of policy.gci.observables, or None with explicit reference_scale/floor_scale
    (custom scales are labelled not pre-registered and are never classified).
    source: 'cfd' (floor 1e-9, stationarity evidence required) or 'moc' (floor 1e-10).
    iteration_error: float >= 0, a per-level list, or iterative_error() results; None is not accepted.
    """
    gp = policy["gci"]
    if observable is not None:
        rules = observable_rules(observable, policy)
        ref_scale, fl_scale, scales = rules["reference_scale"], rules["floor_scale"], "pre-registered"
    else:
        if floor_scale is None:
            raise ValueError("observable=None needs floor_scale (and reference_scale or None)")
        ref_scale, fl_scale, scales = reference_scale, floor_scale, "custom (not pre-registered)"
    if source not in FLOOR_FACTOR:
        raise ValueError(f"source must be one of {sorted(FLOOR_FACTOR)}")
    fs = float(gp["fs_three_or_more_grids"])
    lo, hi = (float(v) for v in gp["observed_order_window"])
    out = {"observable": observable, "scales": scales, "source": source, "policy_version": POLICY_VERSION,
           "f": list(f), "h": list(h), "reference_scale": ref_scale, "floor_scale": fl_scale}

    def finish(status, reason):
        out["status"] = status
        out["reason"] = reason
        out["absolute"] = {"status": status, "reason": reason,
                           "U": out.get("gci_fine21_abs") if status == AVAILABLE else None}
        if ref_scale is None:
            out["relative"] = None
            out["relative_note"] = "no relative form (reference_scale null)"
        elif status != AVAILABLE:
            out["relative"] = {"status": status, "reason": reason, "U_rel": None}
        elif abs(out["f"][0]) < ref_scale:
            out["relative"] = {"status": UNAVAILABLE_NEAR_ZERO_REFERENCE,
                               "reason": f"|f1| = {abs(out['f'][0]):.6g} < reference_scale {ref_scale:g}",
                               "U_rel": None}
        else:
            out["relative"] = {"status": AVAILABLE, "reason": "relative form", "U_rel": out["gci_fine21_rel"]}
        return out

    if len(f) != 3 or len(h) != 3:
        raise ValueError("celik_gci needs exactly three levels; use order_evidence for more")
    if not _finite(*f, *h):
        return finish(UNAVAILABLE_NONFINITE, "non-finite f or h")
    f1, f2, f3 = (float(v) for v in f)
    h1, h2, h3 = (float(v) for v in h)
    out["f"] = [f1, f2, f3]
    if not (0.0 < h1 < h2 < h3):
        return finish(UNAVAILABLE_NONFINITE, "h must satisfy 0 < h1 < h2 < h3")
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    out.update(r21=r21, r32=r32, constant_r=bool(abs(r21 / r32 - 1.0) <= 1e-12), e21=e21, e32=e32,
               ratio_e32_over_e21=(e32 / e21) if e21 != 0.0 else None)
    if source == "cfd":
        prob = _stationarity_problem(stationarity, 3)
        out["stationarity"] = "PASS for all cases" if prob is None else prob
        if prob is not None:
            return finish(UNAVAILABLE_ITERATIVE_CONTAMINATION, prob)
    it_err, it_note = _iteration_error_value(iteration_error)
    out["iteration_error"] = it_err
    if it_err is None:
        return finish(UNAVAILABLE_ITERATIVE_CONTAMINATION, it_note)
    floor = FLOOR_FACTOR[source] * max(abs(f1), fl_scale)
    need = max(float(gp["min_abs_difference_over_iteration_error"]) * it_err, floor)
    out.update(floor=floor, min_difference_required=need)
    if abs(e21) < need or abs(e32) < need:
        return finish(UNAVAILABLE_ZERO_DIFFERENCE,
                      f"|e21| = {abs(e21):.3g}, |e32| = {abs(e32):.3g} below max(10 x iteration error, floor) "
                      f"= {need:.3g}")
    s = 1.0 if e32 / e21 > 0 else -1.0
    out["s"] = s
    out["p_celik_abs"] = celik_abs_order(e21, e32, r21, r32)
    if s < 0:
        return finish(UNAVAILABLE_OSCILLATORY, f"e32/e21 = {e32 / e21:.6g} < 0 (oscillatory convergence)")
    p, why = signed_observed_order(e21, e32, r21, r32)
    out["p"] = p
    out["p_rule"] = why
    if p is None:
        return finish(UNAVAILABLE_NONCONVERGENT, why)
    rp21, rp32 = r21 ** p, r32 ** p
    out["phi_ext21"] = (rp21 * f1 - f2) / (rp21 - 1.0)
    out["phi_ext32"] = (rp32 * f2 - f3) / (rp32 - 1.0)
    out["e_a21"] = abs((f1 - f2) / f1) if f1 != 0.0 else None
    out["e_ext21"] = abs((out["phi_ext21"] - f1) / out["phi_ext21"]) if out["phi_ext21"] != 0.0 else None
    out["gci_fine21_abs"] = fs * abs(e21) / (rp21 - 1.0)
    out["gci_fine21_rel"] = fs * out["e_a21"] / (rp21 - 1.0) if out["e_a21"] is not None else None
    if f2 != 0.0 and out["gci_fine21_rel"]:
        gci32 = fs * abs((f2 - f3) / f2) / (rp32 - 1.0)
        out["asymptotic_ratio"] = {"value": gci32 / (rp21 * out["gci_fine21_rel"]), "role": "diagnostic only",
                                   "tautological": out["constant_r"],
                                   "abs_f1_over_f2": abs(f1 / f2),
                                   "note": ("constant-r triple with p from the same triple: equals |f1/f2| "
                                            "identically (CFD-06)") if out["constant_r"] else "non-constant r"}
    if not (lo <= p <= hi):
        return finish(UNAVAILABLE_ORDER_OUTSIDE_WINDOW, f"p = {p:.6g} outside [{lo:g}, {hi:g}]")
    return finish(AVAILABLE, f"p = {p:.6g} in [{lo:g}, {hi:g}]")


def order_evidence(f_levels, h_levels, *, observable=None, source, iteration_error, stationarity=None,
                   policy=PREREGISTERED_POLICY_REV2, reference_scale=None, floor_scale=None):
    """Overlapping-triplet GCIs (fine to coarse) and the AGREE order-evidence rule (policy agree_order_evidence)."""
    n = len(f_levels)
    if n < 3 or len(h_levels) != n:
        raise ValueError("need at least three levels with matching h")
    gp = policy["gci"]
    dp_max = float(gp["order_stability_max_dp"])
    p_formal = float(gp["nominal_formal_order"])
    st = stationarity if stationarity is not None else None
    trip = []
    for i in range(n - 2):
        it = iteration_error[i:i + 3] if isinstance(iteration_error, (list, tuple)) else iteration_error
        sti = st[i:i + 3] if isinstance(st, (list, tuple)) else st
        trip.append(celik_gci(f_levels[i:i + 3], h_levels[i:i + 3], observable=observable, source=source,
                              iteration_error=it, stationarity=sti, policy=policy,
                              reference_scale=reference_scale, floor_scale=floor_scale))
    ps = [t.get("p") for t in trip]
    all_avail = all(t["status"] == AVAILABLE for t in trip)
    out = {"levels": n, "triplets": trip, "p_triplets": ps, "gci": trip[0], "status": trip[0]["status"]}
    if n == 3:
        p = ps[0]
        ok = all_avail and abs(p - p_formal) <= dp_max
        out.update(order_stable=None, spread_p=None, agree_eligible=bool(ok),
                   rule=f"three levels: |p - {p_formal:g}| <= {dp_max:g}",
                   reason=("AVAILABLE, |p - p_formal| = %.4g" % abs(p - p_formal)) if all_avail
                   else f"fine triplet {trip[0]['status']}")
    else:
        spread = (max(ps) - min(ps)) if all_avail else None
        stable = bool(all_avail and spread <= dp_max)
        out.update(order_stable=stable, spread_p=spread, agree_eligible=stable,
                   rule=f">= 4 levels: every triplet AVAILABLE and max-min p <= {dp_max:g}",
                   reason=("spread %.4g" % spread) if all_avail
                   else "not every triplet AVAILABLE: " + ", ".join(t["status"] for t in trip))
    return out


def representative_h(cell_areas_m2) -> float:
    """Celik Eq.2 (PDF p.1): h = [ (1/N) sum dA_i ]^(1/2) for a 2-D mesh."""
    a = [float(v) for v in cell_areas_m2]
    if not a or not all(math.isfinite(v) and v > 0 for v in a):
        raise ValueError("cell areas must be finite and positive")
    return math.sqrt(sum(a) / len(a))


def h_from_cell_count(n_cells, total_area_m2=1.0) -> float:
    return math.sqrt(float(total_area_m2) / float(n_cells))


# --------------------------------------------------------------------------- iteration and stationarity
def iterative_error(history, *, window=None, policy=PREREGISTERED_POLICY_REV2) -> dict:
    """Celik A1-A3 (PDF pp.3-4) applied to a sampled pseudo-time history (project adaptation).

    lambda_i = |d_i|/|d_{i-1}| (A2, d_i = phi_{i+1} - phi_i), each clipped to the |lambda| < 2 limiter,
    lambda_ave over the last `window` ratios; error of phi_{N-1} = |d_last|/|lambda_ave - 1| (A1 with lambda_ave;
    the A3 numerator is read as the increment). lambda_ave >= 1 is UNAVAILABLE."""
    phi = [float(v) for v in history]
    out = {"method": "Celik A1-A3 on sampled history (project adaptation for pseudo-time histories)",
           "n_samples": len(phi)}
    if len(phi) < 3 or not _finite(*phi):
        out.update(status=UNAVAILABLE, reason="need >= 3 finite samples", iteration_error=None)
        return out
    d = [b - a for a, b in zip(phi[:-1], phi[1:])]
    lim = float(policy["gci"]["lambda_limiter"])
    lam = []
    for a, b in zip(d[:-1], d[1:]):
        if a == 0.0:
            if b == 0.0:
                continue
            lam.append(lim)
        else:
            lam.append(min(abs(b) / abs(a), lim))
    if window is not None:
        lam = lam[-int(window):]
    if not lam:
        out.update(status=AVAILABLE, reason="increments identically zero", lambda_ave=None, iteration_error=0.0,
                   error_final=0.0)
        return out
    lam_ave = sum(lam) / len(lam)
    out["lambda_ave"] = lam_ave
    out["lambda_limiter"] = lim
    if lam_ave >= 1.0 - LAMBDA_ROUNDOFF_GUARD:
        out.update(status=UNAVAILABLE, reason=f"lambda_ave = {lam_ave:.12g} >= 1 (not converging; roundoff guard "
                                              f"{LAMBDA_ROUNDOFF_GUARD:g})", iteration_error=None)
        return out
    err = abs(d[-1]) / (1.0 - lam_ave)
    out.update(status=AVAILABLE, reason="lambda_ave < 1", iteration_error=err, error_final=lam_ave * err,
               refers_to="error of phi_{N-1} (A1); error_final = lambda_ave times it")
    return out


def _window_average(t, y, t0, t1):
    pts = [(ti, yi) for ti, yi in zip(t, y)]
    inside = [(ti, yi) for ti, yi in pts if t0 <= ti <= t1]
    before = [(ti, yi) for ti, yi in pts if ti < t0]
    if before:
        (ta, ya) = before[-1]
        nxt = next((p for p in pts if p[0] >= t0), None)
        if nxt is not None and nxt[0] > ta:
            yb = ya + (nxt[1] - ya) * (t0 - ta) / (nxt[0] - ta)
            inside = [(t0, yb)] + [p for p in inside if p[0] > t0]
    if len(inside) < 2:
        return None
    s = sum(0.5 * (y0 + y1) * (t1_ - t0_) for (t0_, y0), (t1_, y1) in zip(inside[:-1], inside[1:]))
    span = inside[-1][0] - inside[0][0]
    return s / span if span > 0 else None


def stationarity_check(t_flow_s, mdot_in_raw, mdot_out_raw, t_cf_s, cf_vac, *, t_ft_s, t_end_s=None,
                       policy=PREREGISTERED_POLICY_REV2) -> dict:
    """policy.stationarity: time-averaged |mdot_in + mdot_out|/|mdot_out| over [t_end - T_ft, t_end] (raw signed
    patchFlowRate values) and max |CF(t) - CF(t_end)|/|CF(t_end)| over surface-output times in the window."""
    thr = stationarity_thresholds(policy)
    out = {"thresholds": thr, "t_ft_s": t_ft_s, "policy_version": POLICY_VERSION}
    try:
        t = [float(v) for v in t_flow_s]
        mi = [float(v) for v in mdot_in_raw]
        mo = [float(v) for v in mdot_out_raw]
        tc = [float(v) for v in t_cf_s]
        cf = [float(v) for v in cf_vac]
        tft = float(t_ft_s)
    except (TypeError, ValueError) as exc:
        out.update(status=UNAVAILABLE, reason=f"unreadable history: {exc}")
        return out
    if not (len(t) == len(mi) == len(mo) and len(tc) == len(cf)) or not t or not tc:
        out.update(status=UNAVAILABLE, reason="history lengths inconsistent or empty")
        return out
    if not _finite(*t, *mi, *mo, *tc, *cf, tft) or tft <= 0:
        out.update(status=UNAVAILABLE, reason="non-finite history or T_ft <= 0")
        return out
    t_end = float(t_end_s) if t_end_s is not None else min(t[-1], tc[-1])
    t0 = t_end - tft
    out.update(t_end_s=t_end, window_s=[t0, t_end])
    if t[0] > t0 or tc[0] > t0:
        out.update(status=UNAVAILABLE, reason="history does not cover the last flow-through window")
        return out
    if any(v == 0.0 for v, ti in zip(mo, t) if ti >= t0):
        out.update(status=UNAVAILABLE, reason="mdot_out = 0 in window")
        return out
    imb = [abs(a + b) / abs(b) for a, b in zip(mi, mo)]
    avg = _window_average(t, imb, t0, t_end)
    cf_win = [(ti, c) for ti, c in zip(tc, cf) if t0 <= ti <= t_end]
    end = [c for ti, c in zip(tc, cf) if abs(ti - t_end) <= 1e-9 * max(1.0, abs(t_end))]
    if avg is None or len(cf_win) < 2 or not end or end[-1] == 0.0:
        out.update(status=UNAVAILABLE, reason="fewer than two samples in the window or no C_F sample at t_end")
        return out
    cf_end = end[-1]
    drift = max(abs(c - cf_end) / abs(cf_end) for _, c in cf_win)
    ok_m = avg < thr["mass_imbalance_max"]
    ok_c = drift < thr["cf_drift_max"]
    out.update(mass_imbalance=avg, cf_drift=drift, mass_imbalance_ok=ok_m, cf_drift_ok=ok_c,
               n_flow_samples_in_window=sum(1 for ti in t if ti >= t0), n_cf_samples_in_window=len(cf_win),
               status=PASS if (ok_m and ok_c) else FAIL,
               reason="both necessary conditions hold" if (ok_m and ok_c) else
               "failed: " + ", ".join(k for k, ok in (("mass_imbalance", ok_m), ("cf_drift", ok_c)) if not ok))
    if out["status"] == FAIL:
        out["consequence"] = UNAVAILABLE_ITERATIVE_CONTAMINATION
    return out


# --------------------------------------------------------------------------- stationarity report v2 (REPORT-ONLY)
# Proposed AFTER CFD data (opus_c_fix F5; owner decisions D-stat-1, D-stat-2).  The pre-registered gates above
# (PREREGISTERED_POLICY_REV2, STATIONARITY, stationarity_check) are NOT changed and stay binding; this report is
# always returned next to their result.  Thresholds marked POLICY are project choices, not sourced.
V2_SWIRL_POLICY = {"block_ratio_max": 1.25, "n_blocks": 10, "no_monotone_rise_last": 5, "rms_over_u_exit_max": 1e-3,
                   "maxmag_over_u_exit_max": 3e-3, "inlet_uz_abs_max_m_s": 1e-6, "label": "POLICY",
                   # FINAL_PLAN F5 states the 1.25 limit on block means of volAverage(magSqr(U_z)) ("mean_sq"); its
                   # V2/V3 text states it on the vol-rms ("rms"); 1.25 on mean_sq = 1.118 on rms.  Both ratios are
                   # always reported; the gate uses ratio_basis until the owner settles D-swirl-ratio.
                   "ratio_basis": "mean_sq", "ratio_basis_status": "PENDING owner D-swirl-ratio (FINAL_PLAN F5 text)",
                   # Owner decision D-swirl-peak (2026-12-12, IBR-41): the peak |U_z| is REPORTED, not binding.  The
                   # swirl verdict rests on the volume-rms level and the growth tests (block ratio, no monotone rise).
                   # A single-cell maximum against an unsourced limit says little about solution health: on the
                   # Rao/BVP runs it was exceeded by a few wall cells while the rms was flat and swirl carried ~1e-5
                   # of the exit kinetic energy.  Applies to runs evaluated after the decision; earlier verdicts stand.
                   "maxmag_role": "reported", "maxmag_decision": "D-swirl-peak 2026-12-12 (IBR-41)"}
SWIRL_RATIO_BASES = ("mean_sq", "rms")


def swirl_input(swirl_series_out):
    """Adapter: moc_ext_cfd_extract.swirl_series output -> the stationarity_report_v2 swirl argument
    (t_s, mean_sq, max) plus the inlet U_z samples (or None)."""
    sw = swirl_series_out
    if sw.get("status") != AVAILABLE:
        return None, None
    a = {"t_s": sw["swirlMeanSqr"]["t_s"], "mean_sq": sw["swirlMeanSqr"]["value"]}
    if "swirlMax" in sw:
        a["max"] = _np().interp(a["t_s"], sw["swirlMax"]["t_s"], sw["swirlMax"]["value"]) \
            if len(sw["swirlMax"]["t_s"]) != len(a["t_s"]) else sw["swirlMax"]["value"]
    inlet = sw.get("inletU") or {}
    return a, inlet.get("U_z")
V2_SOURCES = {
    "correlated_SE": "Bergmann 2022 eq 5, PDF p.3 (LES statistics; an extrapolation to this explicit Euler run)",
    "MSER": "Bergmann 2022 eqs 1-2, PDF p.2 (used as a start detector only)",
    "celik_relative": "Celik 2008 PDF p.4 (iteration error at least one order below the discretisation error)",
    "ittc_half_range": "ITTC 7.5-03-01-01 PDF p.6 (U_I = (S_U - S_L)/2)"}


def _np():
    import numpy as np
    return np


def correlated_se(y):
    """Standard error of the mean with the integral autocorrelation time tau = 1 + 2 sum rho_k (sum to the first
    non-positive rho_k): SE = std(y) sqrt(tau/N) (form of Bergmann 2022 eq 5, PDF p.3)."""
    np = _np()
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 4:
        return None, None
    d = y - y.mean()
    var = float(np.dot(d, d) / n)
    if var == 0.0:
        return 0.0, 1.0
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(d, m)
    ac = np.fft.irfft(f * np.conj(f), m)[:n] / (var * n)
    tau = 1.0
    for k in range(1, n // 2):
        if ac[k] <= 0.0:
            break
        tau += 2.0 * float(ac[k])
    return math.sqrt(var * tau / n), tau


def mser_start(y, max_fraction=0.5):
    """MSER truncation d* = argmin_{d <= max_fraction N} sum_{i>=d}(y_i - mean_d)^2/(N - d)^2 (Bergmann 2022 eqs
    1-2, PDF p.2)."""
    np = _np()
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 4:
        return None
    rev = y[::-1]
    c1 = np.cumsum(rev)[::-1]
    c2 = np.cumsum(rev * rev)[::-1]
    cnt = np.arange(n, 0, -1, dtype=float)
    ss = c2 - c1 * c1 / cnt
    stat = ss / cnt ** 2
    dmax = max(1, int(max_fraction * n))
    return int(np.argmin(stat[:dmax]))


def _blocks(t, y, t0, t1, n):
    np = _np()
    t, y = np.asarray(t, float), np.asarray(y, float)
    edges = np.linspace(t0, t1, n + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & ((t < b) if b < t1 else (t <= b))
        out.append(float(y[m].mean()) if m.any() else float("nan"))
    return out


def stationarity_report_v2(per_step, *, t_ft_s, e21=None, u_exit_m_s=None, swirl=None, inlet_uz=None,
                           original_cf=None, n_blocks=10) -> dict:
    """REPORT-ONLY amended stationarity diagnostics over the last flow-through window, returned with the unchanged
    pre-registered stationarity_check result ('original').

    per_step: dict with t_s, cf_wall, cf_out, mdot_in_raw, mdot_out_raw (moc_ext_cfd_extract.cf_series).
    swirl: dict with t_s, mean_sq (volAverage magSqr Uz) and optional max (maxMag Uz) series.
    inlet_uz: inlet areaAverage U_z samples.  original_cf: (t_s, cf_vac) at the surface-output times for the
    original cf_drift (default: the per-step CF_out, labelled as a proxy).  e21: relative fine-grid GCI difference
    (Celik relative tests when known)."""
    np = _np()
    out = {"report_only": True, "owner_decisions": ["D-stat-1", "D-stat-2"], "sources": V2_SOURCES,
           "note": ("post-data proposal; the binding gates are the original ones (policy text 'may be tightened, "
                    "never enlarged'); agreement of <CF_wall> and <CF_out> follows from discrete conservation and "
                    "is not an independent check of CF_out")}
    t = np.asarray(per_step["t_s"], float)
    cfw, cfo = np.asarray(per_step["cf_wall"], float), np.asarray(per_step["cf_out"], float)
    mi, mo = np.asarray(per_step["mdot_in_raw"], float), np.asarray(per_step["mdot_out_raw"], float)
    tc, cv = (t, cfo) if original_cf is None else (np.asarray(original_cf[0], float), np.asarray(original_cf[1], float))
    out["original"] = stationarity_check(t, mi, mo, tc, cv, t_ft_s=t_ft_s)
    out["original_cf_input"] = "per-step CF_out (proxy for the surface-output C_F,vac)" if original_cf is None else \
        "surface-output C_F,vac"
    t_end = float(t[-1])
    t0 = t_end - float(t_ft_s)
    if t[0] > t0:
        out.update(status=UNAVAILABLE, reason="history does not cover the last flow-through window")
        return out
    w = t >= t0
    gates = {}
    cf_end = cfw[w][-1]
    drift = float(np.max(np.abs(cfw[w] - cf_end)) / abs(cf_end))
    blocks_cfw = _blocks(t, cfw, t0, t_end, n_blocks)
    gates["cf_wall_drift"] = dict(value=drift, max=STATIONARITY_V2_CF_DRIFT, ok=drift <= STATIONARITY_V2_CF_DRIFT,
                                  block_means=blocks_cfw,
                                  block_range_rel=float((max(blocks_cfw) - min(blocks_cfw)) / abs(np.mean(blocks_cfw))))
    se, tau = correlated_se(cfo[w])
    diff = float(abs(cfw[w].mean() - cfo[w].mean()))
    gates["identity"] = dict(mean_cf_wall=float(cfw[w].mean()), mean_cf_out=float(cfo[w].mean()), abs_diff=diff,
                             se_corr_cf_out=se, tau_samples=tau, ok=bool(se is not None and diff <= 2.0 * se + 1e-15))
    wm = float(abs(mi[w].mean() + mo[w].mean()) / abs(mo[w].mean()))
    bi, bo = _blocks(t, mi, t0, t_end, n_blocks), _blocks(t, mo, t0, t_end, n_blocks)
    bimb = [abs(a + b) / abs(b) for a, b in zip(bi, bo)]
    bdrift = float((max(bi) - min(bi)) / abs(np.mean(bi)))
    gates["mass"] = dict(window_mean_imbalance=wm, block_imbalance_max=float(max(bimb)), mdot_in_block_means=bi,
                         mdot_in_block_range_rel=bdrift, max=STATIONARITY_V2_MASS, ok=wm <= STATIONARITY_V2_MASS)
    se_m, _ = correlated_se(mi[w])
    if e21 is not None and math.isfinite(e21) and e21 != 0.0:
        lim = 0.1 * abs(float(e21))
        rel = dict(window_mean_imbalance=wm, se_mdot_rel=float(se_m / abs(mi[w].mean())) if se_m is not None else None,
                   mdot_block_drift=bdrift, cf_wall_drift=drift)
        gates["celik_relative"] = dict(limit=lim, values=rel, ok=all(v is not None and v <= lim for v in rel.values()))
    else:
        gates["celik_relative"] = dict(status=UNAVAILABLE, reason="e21 not known", ok=None)
    gates["ittc_half_range"] = dict(cf_out=float((cfo[w].max() - cfo[w].min()) / 2.0),
                                    mdot_out=float((mo[w].max() - mo[w].min()) / 2.0), ok=None, role="reported")
    if swirl is not None:
        ts, msq = np.asarray(swirl["t_s"], float), np.asarray(swirl["mean_sq"], float)
        bs = _blocks(ts, msq, t0, t_end, n_blocks)
        last5 = bs[-V2_SWIRL_POLICY["no_monotone_rise_last"]:]
        mono = all(b > a for a, b in zip(last5[:-1], last5[1:]))
        r_msq = bs[-1] / bs[0] if bs[0] > 0 else float("inf")
        r_rms = math.sqrt(r_msq) if math.isfinite(r_msq) else float("inf")
        basis = V2_SWIRL_POLICY["ratio_basis"]
        if basis not in SWIRL_RATIO_BASES:
            raise ValueError(f"ratio_basis {basis!r} not in {SWIRL_RATIO_BASES}")
        ratio = r_msq if basis == "mean_sq" else r_rms
        # least-squares growth of ln(block mean_sq) over the window, per flow-through time (robust to one block)
        tb = t0 + (np.arange(len(bs)) + 0.5) * (t_end - t0) / len(bs)
        pos = np.asarray(bs) > 0
        growth = float(math.exp(np.polyfit(tb[pos] / float(t_ft_s), np.log(np.asarray(bs)[pos]), 1)[0])) \
            if pos.sum() >= 3 else None
        g = dict(block_mean_sq=bs, last_over_first=float(ratio), last_over_first_mean_sq=float(r_msq),
                 last_over_first_rms=float(r_rms), ratio_basis=basis,
                 ratio_basis_status=V2_SWIRL_POLICY["ratio_basis_status"],
                 mean_sq_growth_per_t_ft=growth, monotone_rise_last5=bool(mono),
                 rms_last_block=float(math.sqrt(max(bs[-1], 0.0))))
        flat_both = (r_msq <= V2_SWIRL_POLICY["block_ratio_max"] and not mono)
        g["saturation"] = ("flat over the last T_ft on both ratio definitions" if flat_both else
                           "bounded, saturation not established")
        # Per-test values next to their limits, so a verdict can be read, not only counted.  role "binding" tests
        # decide ok; role "reported" tests are shown with their reference and never change ok.
        checks = {"growth_ratio": dict(value=float(ratio), limit=V2_SWIRL_POLICY["block_ratio_max"], basis=basis,
                                       role="binding", ok=bool(ratio <= V2_SWIRL_POLICY["block_ratio_max"])),
                  "no_monotone_rise": dict(value=bool(mono), n_blocks=V2_SWIRL_POLICY["no_monotone_rise_last"],
                                           role="binding", ok=not mono)}
        if "max" in swirl:
            bmax = _blocks(ts, np.asarray(swirl["max"], float), t0, t_end, n_blocks)
            g["block_mean_maxmag"] = bmax
        if u_exit_m_s:
            lim = V2_SWIRL_POLICY["rms_over_u_exit_max"] * u_exit_m_s
            checks["rms_level"] = dict(value=g["rms_last_block"], limit=lim, over_u_exit=g["rms_last_block"] / u_exit_m_s,
                                       role="binding", ok=bool(g["rms_last_block"] <= lim))
            if "max" in swirl:
                ref = V2_SWIRL_POLICY["maxmag_over_u_exit_max"] * u_exit_m_s
                pk = float(max(bmax))
                checks["peak_maxmag"] = dict(value=pk, reference=ref, over_u_exit=pk / u_exit_m_s,
                                             above_reference=bool(pk > ref), role=V2_SWIRL_POLICY["maxmag_role"],
                                             decision=V2_SWIRL_POLICY["maxmag_decision"])
        if inlet_uz is not None:
            uz = float(np.max(np.abs(np.asarray(inlet_uz, float))))
            g["inlet_uz_abs_max"] = uz
            checks["inlet_uz"] = dict(value=uz, limit=V2_SWIRL_POLICY["inlet_uz_abs_max_m_s"], role="binding",
                                      ok=bool(uz <= V2_SWIRL_POLICY["inlet_uz_abs_max_m_s"]))
        ok = all(c["ok"] for c in checks.values() if c["role"] == "binding")
        g.update(checks=checks, policy=V2_SWIRL_POLICY, ok=bool(ok))
        gates["swirl"] = g
    else:
        gates["swirl"] = dict(status=UNAVAILABLE, reason="no swirl monitor", ok=None)
    k = 1 if len(t) <= 4000 else len(t) // 4000
    tt, yy = t[::k], cfw[::k]
    d = mser_start(yy)
    if d is not None:
        t_d = float(tt[d])
        gates["mser"] = dict(t_start_s=t_d, window_starts_after=bool(t0 >= t_d),
                             record_long_enough=bool((t_end - t[0]) >= 2.0 * (t_d - t[0])), role="start detector only",
                             ok=bool(t0 >= t_d and (t_end - t[0]) >= 2.0 * (t_d - t[0])))
    binding = [v["ok"] for key, v in gates.items() if key in ("cf_wall_drift", "identity", "mass", "swirl", "mser")
               and v.get("ok") is not None]
    if gates["celik_relative"]["ok"] is not None:
        binding.append(gates["celik_relative"]["ok"])
    out.update(window_s=[t0, t_end], gates=gates, status=PASS if binding and all(binding) else FAIL)
    return out


STATIONARITY_V2_CF_DRIFT = 1e-5   # POLICY (same number as the original cf_drift, applied to CF_wall per step)
STATIONARITY_V2_MASS = 1e-5       # POLICY (window-mean form; L1fix3 MEASURED 1.2e-6)


# --------------------------------------------------------------------------- ledger and classifier
def _evidence(u, policy=PREREGISTERED_POLICY_REV2):
    if u is None:
        return None
    if "triplets" in u:
        return u
    p = u.get("p")
    pf = float(policy["gci"]["nominal_formal_order"])
    dp = float(policy["gci"]["order_stability_max_dp"])
    ok = u.get("status") == AVAILABLE and p is not None and abs(p - pf) <= dp
    return {"levels": 3, "triplets": [u], "gci": u, "status": u.get("status"), "agree_eligible": bool(ok),
            "rule": f"three levels: |p - {pf:g}| <= {dp:g} (from a single triplet)"}


def classify(observable, moc_value, cfd_value, u_cfd, u_moc, *, cfd1a_option=None,
             policy=PREREGISTERED_POLICY_REV2) -> dict:
    """rev2.1 classifier: AGREE iff |MOC - CFD| <= sqrt(U_CFD^2 + U_MOC^2) with both GCIs AVAILABLE and order
    evidence, the band at most the cap and (CFD1a) option A; DISAGREE iff larger with both AVAILABLE;
    otherwise UNDETERMINED. cfd1a_option: None (not CFD1a), 'A' (restart ladder admitted) or 'B' (never AGREE)."""
    rules = observable_rules(observable, policy)
    ec, em = _evidence(u_cfd, policy), _evidence(u_moc, policy)
    out = {"observable": observable, "moc_value": moc_value, "cfd_value": cfd_value, "cap": rules["cap"],
           "cap_kind": rules["cap_kind"], "policy_version": POLICY_VERSION, "cfd1a_option": cfd1a_option,
           "band_terms": ["U_CFD", "U_MOC"]}
    if not _finite(moc_value, cfd_value):
        out.update(verdict=UNDETERMINED, reason="non-finite compared values")
        return out
    d = abs(float(moc_value) - float(cfd_value))
    out["difference"] = d
    if cfd1a_option == "B":
        out.update(verdict=UNDETERMINED, reason="CFD1a option B (no admitted restart ladder): never AGREE")
        return out
    if cfd1a_option not in (None, "A"):
        raise ValueError("cfd1a_option must be None, 'A' or 'B'")
    missing = [nm for nm, e in (("U_CFD", ec), ("U_MOC", em)) if e is None or e["gci"]["status"] != AVAILABLE]
    if missing:
        out.update(verdict=UNDETERMINED, reason="GCI not AVAILABLE: " + ", ".join(
            f"{nm} {'absent' if e is None else e['gci']['status']}" for nm, e in (("U_CFD", ec), ("U_MOC", em))
            if nm in missing))
        return out
    uc, um = ec["gci"]["gci_fine21_abs"], em["gci"]["gci_fine21_abs"]
    band = math.sqrt(uc * uc + um * um)
    out.update(U_CFD=uc, U_MOC=um, band=band)
    if d > band:
        out.update(verdict=DISAGREE, reason="|MOC - CFD| > band with both GCIs AVAILABLE")
        return out
    why = []
    if rules["cap"] is None:
        why.append("observable has no cap (never AGREE)")
    elif rules["cap_kind"] == "abs":
        out["band_vs_cap"] = band
        if band > rules["cap"]:
            why.append(f"band {band:.3g} above cap {rules['cap']:g}")
    else:
        ref = abs(float(cfd_value))
        if rules["reference_scale"] is None or ref < rules["reference_scale"]:
            why.append("relative cap needs |CFD value| >= reference_scale")
        else:
            out["band_vs_cap"] = band / ref
            if band / ref > rules["cap"]:
                why.append(f"relative band {band / ref:.3g} above cap {rules['cap']:g}")
    for nm, e in (("U_CFD", ec), ("U_MOC", em)):
        if not e.get("agree_eligible"):
            why.append(f"{nm} lacks order evidence ({e.get('rule')})")
    if why:
        out.update(verdict=UNDETERMINED, reason="; ".join(why))
    else:
        out.update(verdict=AGREE, reason="within band, band <= cap, order evidence for both terms")
    return out


def uncertainty_ledger(observable, moc_value, cfd_value, *, u_cfd=None, u_moc=None, iterative=None,
                       refinement_sensitivity=None, inflow_data_defect=None, geometry=None, starting_model=None,
                       cfd1a_option=None, policy=PREREGISTERED_POLICY_REV2) -> dict:
    """Per-observable ledger. Only U_num (CFD and MOC GCI) enters the band; every other term is reported only."""
    ec, em = _evidence(u_cfd, policy), _evidence(u_moc, policy)
    entries = [
        {"term": "U_num_CFD", "role": "band (when AVAILABLE)",
         "value": ec["gci"].get("gci_fine21_abs") if ec else None, "status": ec["gci"]["status"] if ec else "absent"},
        {"term": "U_num_MOC", "role": "band (when AVAILABLE)",
         "value": em["gci"].get("gci_fine21_abs") if em else None, "status": em["gci"]["status"] if em else "absent"},
        {"term": "iterative_error", "role": "admissibility input (reported)", "value": iterative},
        {"term": "refinement_sensitivity", "role": "reported, never a bound", "value": refinement_sensitivity},
        {"term": "inflow_data_defect", "role": "reported only (never added to band)", "value": inflow_data_defect},
        {"term": "geometry", "role": "reported only (faceting family difference, wedge)", "value": geometry},
        {"term": "starting_model", "role": "reported only (never added to band)", "value": starting_model},
    ]
    return {"observable": observable, "entries": entries,
            "never_added_to_band": list(policy["agreement"]["never_added_to_band"]),
            "classification": classify(observable, moc_value, cfd_value, u_cfd, u_moc, cfd1a_option=cfd1a_option,
                                       policy=policy)}


# --------------------------------------------------------------------------- provenance
def code_fingerprint() -> dict:
    here = Path(__file__).resolve().parent
    files = {name: here / name for name in ("moc_ext_cfd_extract.py", "moc_ext_cfd_uncertainty.py")}
    out = {}
    h = hashlib.sha256()
    for name, path in files.items():
        data = path.read_bytes() if path.exists() else b""
        out[name] = hashlib.sha256(data).hexdigest() if data else None
        h.update(name.encode() + b"\0" + data)
    out["combined"] = h.hexdigest()
    out["policy_sha256"] = POLICY_SHA256
    out["policy_version"] = POLICY_VERSION
    return out
