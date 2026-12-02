"""Tests of the opt-in CFDX uncertainty module (rev2 work package B2; research code, not library).

Pre-registered cases from implementation_spec.work_packages[B2].acceptance; Celik 2008 Table 1 is on
PDF p.2 (printed 078001-2) of propulsion_texts/procedure-for-estimation-and-reporting-of-uncertainty-due-to-dis-2008.pdf.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from lrekit.paths import repository_root as _repository_root

ROOT = Path(_repository_root())
_P = ROOT / "tests" / "experiments" / "nozzle" / "moc_ext_cfd_uncertainty.py"
_SPEC = importlib.util.spec_from_file_location("moc_ext_cfd_uncertainty", _P)
U = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("moc_ext_cfd_uncertainty", U)
_SPEC.loader.exec_module(U)
REV_SPEC = ROOT / "builds/moc_extensions_plan_2026-11-21/rev2/opus_a/revision_spec.json"
PASS3 = [{"status": "PASS"}] * 3


def gci(f, h, **kw):
    kw.setdefault("source", "moc")
    kw.setdefault("iteration_error", 0.0)
    if "observable" not in kw:
        kw.update(observable=None, reference_scale=0.1, floor_scale=1.0)
    return U.celik_gci(f, h, **kw)


def ev(fun, h, **kw):
    kw.setdefault("source", "moc")
    kw.setdefault("iteration_error", 0.0)
    kw.setdefault("observable", "cf_vac")
    return U.order_evidence([fun(x) for x in h], list(h), **kw)


# --------------------------------------------------------------------------- admissibility
@pytest.mark.parametrize("f", [(1.0, 2.0, 2.5), (1.0, 2.0, 3.0)])
def test_constant_r_ratio_in_unit_interval_is_nonconvergent(f):
    r = gci(f, (1.0, 2.0, 4.0))
    assert r["status"] == U.UNAVAILABLE_NONCONVERGENT
    assert r["p"] is None and r["absolute"]["U"] is None


def test_nonconstant_r_convergent_triple_is_available():
    h = (1.0, 2.0, 2.6)
    r = gci([1.0 + x ** 1.5 for x in h], h)
    assert r["ratio_e32_over_e21"] == pytest.approx(0.74597, abs=5e-6)
    assert r["status"] == U.AVAILABLE
    assert abs(r["p"] - 1.5) <= 1e-10
    assert not r["constant_r"]


def test_nonconstant_r_divergent_triple_is_nonconvergent_while_celik_abs_hides_it():
    h = (1.0, 2.0, 2.6)
    r = gci([1.0 + x ** -0.5 for x in h], h)
    assert r["ratio_e32_over_e21"] == pytest.approx(0.29681, abs=5e-6)
    assert r["status"] == U.UNAVAILABLE_NONCONVERGENT
    assert r["p_celik_abs"]["p"] == pytest.approx(0.26630, abs=5e-6)


def test_oscillatory_triple():
    r = gci((1.0, 2.0, 1.5), (1.0, 2.0, 4.0))
    assert r["status"] == U.UNAVAILABLE_OSCILLATORY


def test_second_order_exact():
    h = (1.0, 2.0, 4.0)
    r = gci([1.0 + x * x for x in h], h)
    assert r["status"] == U.AVAILABLE and abs(r["p"] - 2.0) <= 1e-10
    assert r["phi_ext21"] == pytest.approx(1.0, abs=1e-12)
    assert r["gci_fine21_abs"] == pytest.approx(1.25 * 3.0 / 3.0, rel=1e-12)


def test_high_order_offset_triple_outside_window_and_tautological_ratio():
    h = (0.25, 0.5, 1.0)
    f = [100.0 + x * x + 100.0 * x ** 6 for x in h]
    r = gci(f, h)
    assert r["p"] == pytest.approx(5.845, abs=5e-4)
    assert r["status"] == U.UNAVAILABLE_ORDER_OUTSIDE_WINDOW
    ar = r["asymptotic_ratio"]
    assert ar["value"] == pytest.approx(0.98305, abs=5e-6)
    assert ar["value"] == pytest.approx(f[0] / f[1], rel=1e-12)
    assert ar["tautological"] and ar["role"] == "diagnostic only"


def test_near_zero_reference_relative_form_only():
    h = (1.0, 2.0, 4.0)
    r = U.celik_gci([1e-4 + 1e-5 * x * x for x in h], h, observable="p_over_p0_sample", source="moc",
                    iteration_error=0.0)
    assert r["absolute"]["status"] == U.AVAILABLE and abs(r["p"] - 2.0) <= 1e-9
    assert r["relative"]["status"] == U.UNAVAILABLE_NEAR_ZERO_REFERENCE
    r2 = U.celik_gci([0.5 + 1e-3 * x * x for x in h], h, observable="theta_deg_sample", source="moc",
                     iteration_error=0.0)
    assert r2["status"] == U.AVAILABLE and r2["relative"] is None


def test_every_unavailable_branch_reached():
    h = (1.0, 2.0, 4.0)
    good = [1.0 + x * x for x in h]
    assert gci((1.0, float("nan"), 3.0), h)["status"] == U.UNAVAILABLE_NONFINITE
    assert gci(good, (1.0, 1.0, 4.0))["status"] == U.UNAVAILABLE_NONFINITE
    assert gci((1.0, 1.0 + 1e-12, 1.0 + 5e-12), h)["status"] == U.UNAVAILABLE_ZERO_DIFFERENCE
    r = gci(good, h, iteration_error=0.4)
    assert r["status"] == U.UNAVAILABLE_ZERO_DIFFERENCE and r["min_difference_required"] == pytest.approx(4.0)
    assert gci(good, h, iteration_error=0.29)["status"] == U.AVAILABLE
    assert gci(good, h, iteration_error=None)["status"] == U.UNAVAILABLE_ITERATIVE_CONTAMINATION
    bad_it = {"status": U.UNAVAILABLE, "reason": "lambda >= 1"}
    assert gci(good, h, iteration_error=bad_it)["status"] == U.UNAVAILABLE_ITERATIVE_CONTAMINATION
    assert gci(good, h, source="cfd")["status"] == U.UNAVAILABLE_ITERATIVE_CONTAMINATION
    assert gci(good, h, source="cfd", stationarity=PASS3)["status"] == U.AVAILABLE
    assert gci((1.0, 2.0, 1.5), h)["status"] == U.UNAVAILABLE_OSCILLATORY
    assert gci((1.0, 2.0, 2.5), h)["status"] == U.UNAVAILABLE_NONCONVERGENT
    assert gci([1.0 + x ** 3 for x in h], h)["status"] == U.UNAVAILABLE_ORDER_OUTSIDE_WINDOW


def test_floor_scales_with_source():
    h = (1.0, 2.0, 4.0)
    tiny = [1.0 + 2e-10 * x * x for x in h]
    assert gci(tiny, h, source="moc")["status"] == U.AVAILABLE
    assert gci(tiny, h, source="cfd", stationarity=PASS3)["status"] == U.UNAVAILABLE_ZERO_DIFFERENCE


# --------------------------------------------------------------------------- Celik Table 1 (PDF p.2)
def _h(*n):
    return [U.h_from_cell_count(k) for k in n]


def test_celik_table1_monotone_column():
    r = U.celik_gci((6.063, 5.972, 5.863), _h(18000, 8000, 4500), observable=None, reference_scale=0.1,
                    floor_scale=1.0, source="cfd", iteration_error=0.0, stationarity=PASS3)
    assert r["status"] == U.AVAILABLE
    assert round(r["r21"], 3) == 1.5 and round(r["r32"], 3) == 1.333
    assert round(r["p"], 2) == 1.53
    assert round(r["phi_ext21"], 4) == 6.1685
    assert round(100 * r["e_a21"], 1) == 1.5
    assert round(100 * r["e_ext21"], 1) == 1.7
    assert round(100 * r["gci_fine21_rel"], 1) == 2.2


def test_celik_table1_p_below_one_column_outside_window():
    r = U.celik_gci((10.7880, 10.7250, 10.6050), _h(18000, 4500, 980), observable=None, reference_scale=0.1,
                    floor_scale=1.0, source="cfd", iteration_error=0.0, stationarity=PASS3)
    assert round(r["p"], 2) == 0.75
    assert round(r["phi_ext21"], 4) == 10.8801
    assert round(100 * r["gci_fine21_rel"], 1) == 1.1
    assert r["status"] == U.UNAVAILABLE_ORDER_OUTSIDE_WINDOW


def test_celik_table1_oscillatory_column():
    r = U.celik_gci((6.0042, 5.9624, 6.0909), _h(18000, 4500, 980), observable=None, reference_scale=0.1,
                    floor_scale=1.0, source="cfd", iteration_error=0.0, stationarity=PASS3)
    assert r["status"] == U.UNAVAILABLE_OSCILLATORY
    assert round(r["p_celik_abs"]["p"], 2) == 1.51


def test_representative_h_eq2():
    assert U.representative_h([4.0, 4.0, 1.0, 7.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        U.representative_h([1.0, -1.0])


# --------------------------------------------------------------------------- iterative error
def test_iterative_error_geometric_history():
    phi_inf, C = 1.7, 0.3
    hist = [phi_inf + C * 0.9 ** n for n in range(60)]
    r = U.iterative_error(hist, window=20)
    assert r["status"] == U.AVAILABLE and r["lambda_ave"] == pytest.approx(0.9, rel=1e-9)
    true = abs(hist[-2] - phi_inf)
    assert abs(r["iteration_error"] / true - 1.0) <= 0.05
    assert abs(r["error_final"] / abs(hist[-1] - phi_inf) - 1.0) <= 0.05
    h = (1.0, 2.0, 4.0)
    ok = gci([1.0 + x * x for x in h], h, iteration_error=[r, r, r])
    assert ok["status"] == U.AVAILABLE and ok["iteration_error"] == pytest.approx(r["iteration_error"])


@pytest.mark.parametrize("lam", [1.0, 1.05])
def test_iterative_error_nonconverging_unavailable(lam):
    hist = [1.0 + 0.3 * n if lam == 1.0 else 1.0 + 0.3 * lam ** n for n in range(30)]
    r = U.iterative_error(hist)
    assert r["status"] == U.UNAVAILABLE and r["iteration_error"] is None
    assert gci((1.0, 2.0, 5.0), (1.0, 2.0, 4.0), iteration_error=r)["status"] == \
        U.UNAVAILABLE_ITERATIVE_CONTAMINATION


def test_iterative_error_limiter_clips():
    phi = np.cumsum([0.0, 1e-9, 1.0 - 1e-9, 1e-6, 1e-7])
    r = U.iterative_error(phi)
    d = np.diff(phi)
    assert r["lambda_limiter"] == 2.0
    assert r["lambda_ave"] == pytest.approx((2.0 + d[2] / d[1] + d[3] / d[2]) / 3.0, rel=1e-6)
    assert r["status"] == U.AVAILABLE


# --------------------------------------------------------------------------- stationarity
def _histories(imb, drift, t_ft=1.0, n_ft=10.0, n=2001):
    t = np.linspace(0.0, n_ft * t_ft, n)
    mo = np.full(n, 2.0)
    mi = -(1.0 - imb) * mo
    tc = t[::20]
    cf = 1.6 * (1.0 + drift * np.clip((tc[-1] - tc) / t_ft, 0.0, None))
    return t, mi, mo, tc, cf


@pytest.mark.parametrize("imb,drift,ok", [(2e-4, 0.0, False), (0.0, 2e-5, False), (5e-5, 5e-6, True)])
def test_stationarity_gate(imb, drift, ok):
    t, mi, mo, tc, cf = _histories(imb, drift)
    s = U.stationarity_check(t, mi, mo, tc, cf, t_ft_s=1.0)
    assert s["thresholds"] == {"mass_imbalance_max": 1e-4, "cf_drift_max": 1e-5}
    assert s["status"] == (U.PASS if ok else U.FAIL)
    assert s["mass_imbalance"] == pytest.approx(imb, abs=1e-12)
    assert s["cf_drift"] == pytest.approx(drift, rel=1e-6, abs=1e-15)
    h = (1.0, 2.0, 4.0)
    r = U.celik_gci([1.0 + x * x for x in h], h, observable="cf_vac", source="cfd", iteration_error=0.0,
                    stationarity=[s, {"status": U.PASS}, {"status": U.PASS}])
    assert r["status"] == (U.AVAILABLE if ok else U.UNAVAILABLE_ITERATIVE_CONTAMINATION)


def test_stationarity_window_not_covered():
    t, mi, mo, tc, cf = _histories(0.0, 0.0, n_ft=0.5)
    assert U.stationarity_check(t, mi, mo, tc, cf, t_ft_s=1.0)["status"] == U.UNAVAILABLE


# --------------------------------------------------------------------------- order evidence and stability
def test_order_evidence_three_levels():
    e2 = ev(lambda x: 1.6 + 0.01 * x * x, (1.0, 2.0, 4.0))
    assert e2["agree_eligible"] and e2["order_stable"] is None
    e12 = ev(lambda x: 1.6 + 0.01 * x ** 1.2, (1.0, 2.0, 4.0))
    assert e12["gci"]["status"] == U.AVAILABLE and not e12["agree_eligible"]
    c = U.classify("cf_vac", 1.6, 1.6, e12, e2)
    assert c["verdict"] == U.UNDETERMINED and "order evidence" in c["reason"]


def test_order_evidence_four_levels_stable_and_unstable():
    h = (1.0, 2.0, 4.0, 8.0)
    stable = ev(lambda x: 1.6 + 1e-3 * x ** 1.6, h)
    assert stable["order_stable"] and stable["agree_eligible"]
    assert all(abs(p - 1.6) <= 1e-9 for p in stable["p_triplets"])
    bad = U.order_evidence([10.0, 11.0, 15.0, 24.2], list(h), observable="cf_vac", source="moc", iteration_error=0.0)
    assert all(t["status"] == U.AVAILABLE for t in bad["triplets"])
    assert bad["spread_p"] > 0.5 and not bad["order_stable"] and not bad["agree_eligible"]
    contaminated = ev(lambda x: 1.6 + 1e-3 * x * x + (0.05 if x > 6 else 0.0), h)
    assert not contaminated["order_stable"]
    good = U.order_evidence([10.0 + 1e-3 * x * x for x in h], list(h), observable="cf_vac", source="moc",
                            iteration_error=0.0)
    assert good["agree_eligible"]
    c = U.classify("cf_vac", 10.0, 10.0, bad, good)
    assert c["verdict"] == U.UNDETERMINED and "U_CFD lacks order evidence" in c["reason"]
    assert U.classify("cf_vac", 10.0, 10.0, good, good)["verdict"] == U.AGREE


# --------------------------------------------------------------------------- classifier and ledger
def _terms(c_cfd=1e-4, c_moc=1e-4, f=1.6):
    h = (1.0, 2.0, 4.0)
    u_cfd = ev(lambda x: f + c_cfd * x * x, h)
    u_moc = ev(lambda x: f + c_moc * x * x, h)
    return u_cfd, u_moc


def test_classifier_agree_disagree():
    u_cfd, u_moc = _terms()
    band = math.hypot(u_cfd["gci"]["gci_fine21_abs"], u_moc["gci"]["gci_fine21_abs"])
    a = U.classify("cf_vac", 1.6001, 1.6001 + 0.5 * band, u_cfd, u_moc)
    assert a["verdict"] == U.AGREE and a["band"] == pytest.approx(band)
    d = U.classify("cf_vac", 1.6001, 1.6001 + 2.0 * band, u_cfd, u_moc)
    assert d["verdict"] == U.DISAGREE


def test_band_above_cap_is_undetermined():
    u_cfd, u_moc = _terms(c_cfd=2e-3, c_moc=2e-3)
    c = U.classify("cf_vac", 1.602, 1.603, u_cfd, u_moc)
    assert c["difference"] <= c["band"] and c["band_vs_cap"] > 1e-3
    assert c["verdict"] == U.UNDETERMINED and "above cap" in c["reason"]
    led = U.uncertainty_ledger("cf_vac", 1.602, 1.603, u_cfd=u_cfd, u_moc=u_moc)
    assert led["classification"]["verdict"] == U.UNDETERMINED


@pytest.mark.parametrize("delta", [0.0, 3e-4, 1e-2])
def test_starting_model_term_never_changes_verdict(delta):
    u_cfd, u_moc = _terms()
    base = U.uncertainty_ledger("cf_vac", 1.6001, 1.6001 + delta, u_cfd=u_cfd, u_moc=u_moc)
    more = U.uncertainty_ledger("cf_vac", 1.6001, 1.6001 + delta, u_cfd=u_cfd, u_moc=u_moc, starting_model=0.05,
                                geometry=0.02, inflow_data_defect=1e-3, refinement_sensitivity=4e-5)
    assert base["classification"]["verdict"] == more["classification"]["verdict"]
    assert base["classification"]["band"] == more["classification"]["band"]
    roles = {e["term"]: e["role"] for e in more["entries"]}
    assert "never" in roles["starting_model"] and "never a bound" in roles["refinement_sensitivity"]


def test_cfd1a_option_b_and_no_cap_never_agree():
    u_cfd, u_moc = _terms()
    assert U.classify("cf_vac", 1.6001, 1.6001, u_cfd, u_moc, cfd1a_option="B")["verdict"] == U.UNDETERMINED
    assert U.classify("cf_vac", 1.6001, 1.6001, u_cfd, u_moc, cfd1a_option="A")["verdict"] == U.AGREE
    s_cfd = ev(lambda x: 0.5 + 1e-4 * x * x, (1.0, 2.0, 4.0), observable="sonic_x_over_rt")
    c = U.classify("sonic_x_over_rt", 0.5001, 0.5001, s_cfd, s_cfd)
    assert c["verdict"] == U.UNDETERMINED and "no cap" in c["reason"]
    missing = U.classify("cf_vac", 1.6, 1.6, None, u_moc)
    assert missing["verdict"] == U.UNDETERMINED


# --------------------------------------------------------------------------- policy
def test_policy_equals_revision_spec_and_is_frozen():
    spec = json.loads(REV_SPEC.read_text())["preregistered_policy"]
    assert U.thaw(U.PREREGISTERED_POLICY_REV2) == spec
    assert U.POLICY_SHA256 == U.policy_sha256() and U.POLICY_VERSION == "rev2.1"
    assert U.PREREGISTERED_POLICY_REV2["version"].startswith("rev2.1")
    with pytest.raises(TypeError):
        U.PREREGISTERED_POLICY_REV2["gci"]["observed_order_window"] = (0.5, 3.0)
    assert U.stationarity_thresholds() == {"mass_imbalance_max": 1e-4, "cf_drift_max": 1e-5}


def test_every_classified_observable_has_scales_and_cap_or_never_agree():
    pol = U.PREREGISTERED_POLICY_REV2
    assert set(U.CAP_KEY) == set(pol["gci"]["observables"])
    for obs, spec in pol["gci"]["observables"].items():
        r = U.observable_rules(obs)
        assert r["floor_scale"] is not None and "reference_scale" in spec
        if spec["cap"] is None:
            assert r["cap"] is None
            continue
        value, kind = spec["cap"].split()[0], ("rel" if "relative" in spec["cap"] else "abs")
        assert r["cap"] == float(value) and r["cap_kind"] == kind


def test_code_fingerprint():
    fp = U.code_fingerprint()
    assert fp["moc_ext_cfd_uncertainty.py"] and fp["moc_ext_cfd_extract.py"]
    assert len(fp["combined"]) == 64 and fp["policy_sha256"] == U.POLICY_SHA256
