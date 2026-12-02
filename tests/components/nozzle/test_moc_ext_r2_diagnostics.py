"""Pure-function tests for the rev2 B3 diagnostics (moc_ext_r2_d1..d7 and the opus_b manifest comparator)."""

from __future__ import annotations

import importlib.util
import math
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.experiments.nozzle import moc_ext_r2_d1_tdk_factor as d1
from tests.experiments.nozzle import moc_ext_r2_d2_exit_plane_mach as d2
from tests.experiments.nozzle import moc_ext_r2_d3_kl_throat_cd as d3
from tests.experiments.nozzle import moc_ext_r2_d4_thrust_mass_pair as d4
from tests.experiments.nozzle import moc_ext_r2_d5_fixed_wall_ladder as d5
from tests.experiments.nozzle import moc_ext_r2_d6_inflow_plane as d6
from tests.experiments.nozzle import moc_ext_r2_d7_plane_restart as d7

REPO = Path(__file__).resolve().parents[3]
MANIFEST = REPO / "builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B3/opus_b_manifest.py"
R2 = REPO / "builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B3"


def _manifest_module():
    if not MANIFEST.exists():
        pytest.skip("package manifest helper not present")
    spec = importlib.util.spec_from_file_location("opus_b_manifest", MANIFEST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_comparator_identical_and_changed(tmp_path):
    m = _manifest_module()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_text("{}")
    (tmp_path / "y.npz").write_bytes(b"\x00\x01")
    before = m.build_manifest(tmp_path)
    assert m.compare_manifests(before, m.build_manifest(tmp_path))["status"] == "PASS"
    (tmp_path / "y.npz").write_bytes(b"\x00\x02")
    (tmp_path / "z.txt").write_text("new")
    (tmp_path / "a" / "x.json").unlink()
    cmp = m.compare_manifests(before, m.build_manifest(tmp_path))
    assert cmp["status"] == "FAIL-INTEGRITY"
    assert cmp["changed"] == ["y.npz"] and cmp["added"] == ["z.txt"] and cmp["removed"] == ["a/x.json"]


def test_d5_time_projection_rule():
    p = d5.project_l4(5.0, 10.0, 30.0)
    assert p["projected_total_s"] == pytest.approx(135.0) and p["run_L4"]
    assert not d5.project_l4(100.0, 300.0, 600.0)["run_L4"]
    assert d5.project_l4(300.0, 300.0, 450.0)["projected_total_s"] == pytest.approx(1725.0)
    assert d5.project_l4(250.0, 250.0, 500.0)["run_L4"] is False
    assert d5.project_l4(200.0, 400.0, 400.0)["projected_total_s"] == pytest.approx(1400.0)
    assert d5.project_l4(375.0, 375.0, 375.0)["run_L4"] is True
    assert d5.child_timeout(100.0) == pytest.approx(1580.0)


def test_d1_identity_exact_and_numeric():
    ex = d1.exact_identity_check()
    assert ex["exact_zero"] and ex["points"] == 243
    rows, worst = d1.numeric_grid()
    assert worst <= 1e-12
    r = next(x for x in rows if x["eta"] == 0.98 and x["dF_over_F"] == 0.02)
    assert r["relative_effect_on_isp"] == pytest.approx(0.02 * 0.02, rel=1e-9)
    assert all(abs(x["difference_s"]) <= 1e-12 * x["isp_cr178628_s"] for x in rows
               if x["eta"] == 1.0 or x["dF_over_F"] == 0.0)
    eta, isp, mdot, dF, g0 = (Fraction(97, 100), Fraction(4827, 10), Fraction(1, 2), Fraction(30), Fraction(98, 10))
    assert d1.rev1_form(eta, isp, mdot, dF, g0) - d1.cr178628_form(eta, isp, mdot, dF, g0) == \
        d1.placement_difference(eta, mdot, dF, g0)


def test_d1_tp2725_adjusted_reproduction():
    rows = d1.tp2725_rows()
    assert len(rows) == 7
    assert all(r["status"] == "PASS" and r["abs_diff_s"] <= 0.02 for r in rows)
    r112 = next(r for r in rows if r["reading"] == 112)
    assert r112["INFERENCE_tp2725_minus_cr178628_s"] == pytest.approx(r112["INFERENCE_check_(1-eta)*deficit_s"])


def test_d2_quadrature_uniform_profile():
    g, M, R = 1.23, 2.5, 2.0
    r = np.linspace(0.0, R, 101)
    ex = d2.exit_plane_integrals(r, np.full_like(r, M), np.zeros_like(r), g)
    T, p, rho = (float(v) for v in d2.isentropic(M, g))
    u = M * math.sqrt(g * T)
    assert ex["mdot"] == pytest.approx(math.pi * R * R * rho * u, rel=1e-12)
    assert ex["cf_vac"] == pytest.approx((g * M * M * p + p) * R * R, rel=1e-12)
    assert ex["mbar"] == pytest.approx(M, rel=1e-12)
    x = np.linspace(1.0, 2.0, 41)
    rr = np.linspace(0.3, 1.7, 41)
    pl = d2.polyline_integrals(x, rr, np.full_like(x, M), np.zeros_like(x), g)
    area = math.pi * (rr[-1] ** 2 - rr[0] ** 2)
    assert pl["mdot_abs"] == pytest.approx(area * rho * u, rel=1e-12)
    assert pl["mdot_signed"] == pytest.approx(area * rho * u, rel=1e-12) and pl["n_reverse_flux_segments"] == 0
    assert pl["cf_vac"] == pytest.approx(area * (rho * u * u + p) / math.pi, rel=1e-12)
    assert pl["mbar"] == pytest.approx(M, rel=1e-12)


def test_d2_weighting_with_flow_angle():
    g, M, th, R = 1.23, 2.5, 0.3, 2.0
    T, p, rho = (float(v) for v in d2.isentropic(M, g))
    V = M * math.sqrt(g * T)
    r = np.linspace(0.0, R, 101)
    ex = d2.exit_plane_integrals(r, np.full_like(r, M), np.full_like(r, th), g)
    assert ex["mdot"] == pytest.approx(math.pi * R * R * rho * V * math.cos(th), rel=1e-12)
    assert ex["cf_vac"] == pytest.approx((rho * (V * math.cos(th)) ** 2 + p) * R * R, rel=1e-12)
    t, w = np.polynomial.legendre.leggauss(64)
    y, w = 0.5 * (t + 1.0), 0.5 * w
    Ty, _, rhoy = d2.isentropic(2.0 + 0.5 * y, g)
    wy = rhoy * (2.0 + 0.5 * y) * np.sqrt(g * Ty) * y
    ref_ux = np.sum(w * (2.0 + 0.5 * y) * wy * np.cos(0.35 * y)) / np.sum(w * wy * np.cos(0.35 * y))
    ref_V = np.sum(w * (2.0 + 0.5 * y) * wy) / np.sum(w * wy)
    assert abs(ref_ux - ref_V) > 1e-3
    r = np.linspace(0.0, 1.0, 4001)
    ex = d2.exit_plane_integrals(r, 2.0 + 0.5 * r, 0.35 * r, g)
    assert ex["mbar"] == pytest.approx(ref_ux, abs=1e-7)
    assert ex["mdot"] == pytest.approx(2.0 * math.pi * np.sum(w * wy * np.cos(0.35 * y)), rel=1e-7)
    k, x0, x1, r0, r1 = 0.4 / 1.4, 1.0, 1.4, 0.3, 1.7
    u, v, A = V * math.cos(0.25), V * math.sin(0.25), r1 * r1 - r0 * r0
    pl = d2.polyline_integrals(np.linspace(x0, x1, 41), np.linspace(r0, r1, 41), np.full(41, M), np.full(41, 0.25), g)
    assert (x1 - x0) / (r1 - r0) == pytest.approx(k)
    assert pl["mdot_abs"] == pytest.approx(math.pi * rho * (u - v * k) * A, rel=1e-12)
    assert pl["cf_vac"] == pytest.approx((rho * u * (u - v * k) + p) * A, rel=1e-12)
    xs, rs, Ms, ts = (np.array(a) for a in ((1.0, 1.3, 1.9), (0.2, 0.8, 1.5), (2.0, 2.4, 3.0), (0.0, 0.2, 0.4)))
    Mm, tm, rm, dx, dr = 0.5 * (Ms[1:] + Ms[:-1]), 0.5 * (ts[1:] + ts[:-1]), 0.5 * (rs[1:] + rs[:-1]), np.diff(xs), \
        np.diff(rs)
    Tm, pm, rhom = d2.isentropic(Mm, g)
    um, vm = Mm * np.sqrt(g * Tm) * np.cos(tm), Mm * np.sqrt(g * Tm) * np.sin(tm)
    flux = um * dr - vm * dx
    wn = 2.0 * math.pi * rm * rhom * flux
    pl = d2.polyline_integrals(xs, rs, Ms, ts, g)
    assert pl["mdot_abs"] == pytest.approx(np.abs(wn).sum(), rel=1e-12)
    assert pl["mbar"] == pytest.approx(np.sum(Mm * np.abs(wn)) / np.abs(wn).sum(), rel=1e-12)
    assert pl["cf_vac"] == pytest.approx(np.sum(2.0 * rm * (rhom * um * flux + pm * dr)), rel=1e-12)
    w_ux = rhom * um * rm * dr
    assert abs(np.sum(Mm * w_ux) / w_ux.sum() - pl["mbar"]) > 1e-2


def test_d3_binding_decision():
    ct, tt = 0.9944, 7.9e-4
    ok = d3.binding_decision(0.9945, 0.9945, ct, tt)
    assert ok["binding"] == "PASS" and ok["within_bound"] and ok["C_D_le_1"]
    above = d3.binding_decision(1.0002, 1.0002, 0.9995, tt)
    assert above["within_bound"] and not above["C_D_le_1"] and above["binding"] == "FAIL"
    above_n = d3.binding_decision(1.002, 0.999, ct, tt)
    assert above_n["within_bound"] and above_n["bound"] == pytest.approx(tt + 0.009) and above_n["binding"] == "FAIL"
    assert d3.binding_decision(1.0, 1.0, 0.9995, tt)["binding"] == "PASS"
    out = d3.binding_decision(0.9968, 0.9968, ct, tt)
    assert out["C_D_le_1"] and not out["within_bound"] and out["binding"] == "FAIL"
    assert d3.binding_decision(ct + 0.0015, ct + 0.0012, ct, tt)["binding"] == "PASS"
    assert d3.binding_decision(ct + 0.0015, ct + 0.0013, ct, tt)["binding"] == "FAIL"
    assert d3.binding_decision(ct - 0.0007, ct - 0.0007, ct, -tt)["binding"] == "PASS"
    assert d3.binding_decision(ct + 0.0005, ct + 0.0005, ct, tt)["cd_start_64_minus_cd_throat"] == pytest.approx(5e-4)


def test_d3_start_line_table_uses_binding_decision():
    if not (d3.E09B / "e09b_lines.npz").exists():
        pytest.skip("rev1 e09b lines not present")
    starts, _ = d3.start_line_table(0.9944470979367295, 7.934291683333332e-4)
    for v, d in starts.items():
        lv = d["levels"]
        assert all(x["reproduced"] for x in lv.values())
        ref = d3.binding_decision(lv["64"]["C_D"], lv["48"]["C_D"], 0.9944470979367295, 7.934291683333332e-4)
        assert {k: d[k] for k in ref} == ref


def test_d3_signed_vs_absolute_start_flux():
    from lrekit.components.nozzle.solvers.moc import CharPoint
    from lrekit.core.gas_dynamics import mach_angle, prandtl_meyer
    g, M, th = 1.23, 1.4, -0.5

    def cp(x, r, t):
        nu = prandtl_meyer(M, g)
        return CharPoint(x=x, r=r, theta=t, M=M, nu=nu, mu=mach_angle(M), compat_plus=t + nu, compat_minus=t - nu)
    s_ref, a_ref = d3.signed_abs_flux([cp(0.5, 0.0, 0.0), cp(0.5, 0.5, 0.0), cp(0.5, 1.0, 0.0)], g)
    assert s_ref == a_ref > 0
    s, a = d3.signed_abs_flux([cp(3.0, 0.0, th), cp(3.0, 0.5, th), cp(0.5, 1.0, th)], g)
    q = math.cos(th) + 5.0 * math.sin(th)
    assert q < 0
    assert s == pytest.approx(s_ref * (0.25 * math.cos(th) + 0.75 * q), rel=1e-12)
    assert a == pytest.approx(s_ref * (0.25 * math.cos(th) + 0.75 * abs(q)), rel=1e-12)


def test_d3_closed_forms_and_throat_integral():
    assert d3.eq14(1.23, 1.5) == pytest.approx(0.9944269, abs=5e-8)
    assert d3.eq13(1.23, 1.5) == pytest.approx(0.9884749, abs=5e-8)
    assert d3.t3(1.23, 1.5) == pytest.approx(0.0007934, abs=5e-8)
    c32, c64 = d3.throat_cd(1.23, 1.5, 32), d3.throat_cd(1.23, 1.5, 64)
    assert abs(c64 - c32) <= 1e-12
    assert abs(c64 - d3.eq14(1.23, 1.5)) <= d3.t3(1.23, 1.5)
    assert d3.throat_cd(1.23, 1.5, 64, sign=-1.0) == c64
    assert d3.throat_cd(1.4, 1e6, 32) == pytest.approx(1.0, abs=1e-6)


def test_d4_closure_algebra():
    cf_moc, cf_1d, cd, eps = 1.58, 1.633, 1.0075, 4.973
    for pa in (0.0, 0.05, 0.01):
        cl = d4.closure(cf_moc, cf_1d, cd, eps, pa)
        assert cl["cf_pa"] == pytest.approx(cl["cf_pa_direct"], abs=1e-12)
        assert cl["eta_m"] * cd == pytest.approx(cl["lambda"], rel=1e-15)
    b = d4.lambda_only_bias(cd)
    assert (1.0 + b["mdot"]) * (1.0 + b["isp"]) == pytest.approx(1.0, abs=1e-15)
    a = d4.ambient_error(0.967, cf_1d, eps, 0.02)
    assert a["abs_diff"] == pytest.approx(a["predicted_(1-lambda)*eps*pa"], abs=1e-12)
    g = 1.4
    assert d4.mdot_1d_ideal(g) == pytest.approx(math.pi * (2 / 2.4) ** 2.5 * math.sqrt(2.8 / 2.4), rel=1e-14)


def test_d6_spacelike_margin():
    assert d6.spacelike_margin_deg(2.0, 0.0) == pytest.approx(60.0)
    assert d6.spacelike_margin_deg(2.0, math.radians(-10.0)) == pytest.approx(50.0)
    assert d6.spacelike_margin_deg(1.0, 0.0) == pytest.approx(0.0, abs=1e-12)
    m = d6.spacelike_margin_deg(np.array([1.1, 3.0]), np.array([0.0, math.radians(30.0)]))
    assert m[0] == pytest.approx(90.0 - math.degrees(math.asin(1 / 1.1)))
    assert m[1] == pytest.approx(60.0 - math.degrees(math.asin(1 / 3.0)))


def _synthetic_net(n_rows=6, n_pts=5):
    def node(x, r):
        return SimpleNamespace(x=x, r=r, M=1.5 + 0.3 * x + 0.2 * r, theta=0.1 * r - 0.05 * x)
    rows, parents = [], [None]
    for j in range(n_rows):
        rows.append([node(0.2 * j + 0.05 * i, 1.0 - i / (n_pts - 1)) for i in range(n_pts)])
        if j:
            parents.append([{"cplus": (j - 1, 1), "cminus": None}]
                           + [{"cplus": (j - 1, i), "cminus": (j, i - 1)} for i in range(1, n_pts - 1)]
                           + [{"cplus": None, "cminus": (j, n_pts - 2)}])
    return rows, parents


def test_d6_triangulation_and_linear_interpolation():
    assert len(d6.ladder_triangles(3, 4)) == 7
    rows, parents = _synthetic_net()
    xy, st, strip = d6.net_triangles(rows, parents)
    area = 0.5 * ((xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1])
                  - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1]))
    assert np.all(area > 0) and set(strip) == set(range(1, len(rows)))
    assert area.sum() == pytest.approx(0.2 * (len(rows) - 1) * 1.0)
    r = np.linspace(0.0, 1.0, 201)
    val, found, hits, spread, used = d6.sample_vertical_line(xy, st, 0.5, r)
    assert found.all() and spread <= 1e-12
    assert np.allclose(val[:, 0], 1.5 + 0.3 * 0.5 + 0.2 * r, atol=1e-12)
    assert np.allclose(val[:, 1], 0.1 * r - 0.05 * 0.5, atol=1e-12)
    _, found_out, _, _, _ = d6.sample_vertical_line(xy, st, 5.0, r)
    assert not found_out.any()


def test_d6_plane_mdot_uniform():
    g, M = 1.23, 1.8
    r = np.linspace(0.0, 1.3, 2001)
    s = d6.plane_states(M, 0.0, g)
    expect = math.pi * 1.3 ** 2 * float(s["rho_over_rho0"]) * float(s["u_over_a0"]) * math.sqrt(g)
    assert d6.plane_mdot(r, np.full_like(r, M), np.zeros_like(r), g) == pytest.approx(expect, rel=1e-12)
    ex = d2.exit_plane_integrals(r, np.full_like(r, M), np.zeros_like(r), g)
    assert ex["mdot"] == pytest.approx(expect, rel=1e-12)


def test_d3_signed_vs_absolute_flux_horizontal_segment():
    from lrekit.components.nozzle.solvers.moc import CharPoint
    from lrekit.components.nozzle.solvers.nasa import MOCNode
    from lrekit.core.gas_dynamics import mach_angle, prandtl_meyer
    g, M, th = 1.23, 1.6, -0.2

    def cp(x, r):
        nu = prandtl_meyer(M, g)
        return CharPoint(x=x, r=r, theta=th, M=M, nu=nu, mu=mach_angle(M), compat_plus=th + nu, compat_minus=th - nu)
    pts = [cp(0.0, 0.0), cp(1.0, 0.5), cp(0.0, 0.5)]
    n = MOCNode.from_char_point(pts[0], g)
    m1d = d4.mdot_1d_ideal(g)
    q_flat = 0.5 * math.pi * 1.0 * (2.0 * n.rho * n.v) * 1.0
    q_slant = n.rho * (n.u - 2.0 * n.v) * math.pi * 0.25
    assert q_flat < 0 < q_slant
    s, a = d3.signed_abs_flux(pts, g)
    assert s == pytest.approx((q_flat + q_slant) / m1d, rel=1e-12)
    assert a == pytest.approx((abs(q_flat) + q_slant) / m1d, rel=1e-12)


def _linear_plane(n=2001, r_top=1.24):
    r = np.linspace(0.0, r_top, n)
    return r, 1.5 + 0.4 * r, 0.3 * r


def test_d7_plane_to_initial_line_conversion():
    from lrekit.core.gas_dynamics import prandtl_meyer
    g, x_s = 1.23, 0.55
    r, M, th = _linear_plane()
    pts = d7.plane_to_initial_line(r, M, th, x_s, 129, g)
    rr = np.array([p.r for p in pts])
    assert len(pts) == 129 and all(p.x == x_s for p in pts)
    assert rr[0] == 0.0 and rr[-1] == r[-1] and np.all(np.diff(rr) > 0)
    assert np.allclose(np.diff(rr), r[-1] / 128, rtol=0, atol=1e-15)
    assert np.allclose([p.M for p in pts], 1.5 + 0.4 * rr, rtol=0, atol=1e-13)
    assert np.allclose([p.theta for p in pts], 0.3 * rr, rtol=0, atol=1e-14)
    for p in pts[::16]:
        assert p.nu == pytest.approx(prandtl_meyer(p.M, g), rel=1e-15)
        assert p.mu == pytest.approx(math.asin(1.0 / p.M), rel=1e-14)
        assert p.compat_plus == pytest.approx(p.theta + p.nu, rel=1e-15)
        assert p.compat_minus == pytest.approx(p.theta - p.nu, rel=1e-15)
    lv = {n: np.array([p.r for p in d7.plane_to_initial_line(r, M, th, x_s, n, g)]) for n in (33, 65, 129, 257)}
    assert np.array_equal(lv[65][::2], lv[33]) and np.array_equal(lv[257][::2], lv[129])
    Mk = M.copy()
    Mk[1000] += 0.05
    k = d7.plane_to_initial_line(r, Mk, th, x_s, 2001, g)
    assert k[1000].M == pytest.approx(Mk[1000], abs=1e-15) and k[999].M == pytest.approx(M[999], abs=1e-15)
    with pytest.raises(ValueError):
        d7.plane_to_initial_line(r + 1e-3, M, th, x_s, 33, g)
    with pytest.raises(ValueError):
        d7.plane_to_initial_line(r[::-1], M, th, x_s, 33, g)
    with pytest.raises(ValueError):
        d7.plane_to_initial_line(r, np.full_like(r, 0.95), th, x_s, 33, g)
    with pytest.raises(ValueError):
        d7.plane_to_initial_line(r, M, th, x_s, 2, g)


def _line(xs, rs, M, ths, g=1.23):
    from lrekit.components.nozzle.solvers.moc import CharPoint
    from lrekit.core.gas_dynamics import mach_angle, prandtl_meyer
    nu = prandtl_meyer(M, g)
    return [CharPoint(x=x, r=r, theta=t, M=M, nu=nu, mu=mach_angle(M), compat_plus=t + nu, compat_minus=t - nu)
            for x, r, t in zip(xs, rs, ths)]


def test_d7_spacelike_check():
    g = 1.23
    r, M, th = _linear_plane(n=401)
    pts = d7.plane_to_initial_line(r, M, th, 0.55, 65, g)
    sl = d7.spacelike_check(pts)
    ref = d6.spacelike_margin_deg([p.M for p in pts], [p.theta for p in pts])
    assert sl["spacelike"] and sl["min_margin_deg"] == pytest.approx(float(ref.min()), abs=1e-10)
    assert d7.spacelike_check(pts[::-1])["min_margin_deg"] == pytest.approx(sl["min_margin_deg"], abs=1e-10)
    M0, t0 = 2.0, 0.1
    mu = math.asin(1.0 / M0)
    for frac, ok in ((0.9, False), (1.1, True), (-0.9, False), (-1.1, True)):
        phi = t0 - frac * mu
        s = np.linspace(0.0, 1.0, 5)
        res = d7.spacelike_check(_line(s * math.cos(phi), 1.0 + s * math.sin(phi), M0, [t0] * 5))
        assert res["spacelike"] is ok
        assert res["min_margin_deg"] == pytest.approx(math.degrees((abs(frac) - 1.0) * mu), abs=1e-9)
    along = d7.spacelike_check(_line([0.0, 0.5, 1.0], [0.5, 0.5, 0.5], M0, [0.0] * 3))
    assert not along["spacelike"] and along["min_margin_deg"] == pytest.approx(-math.degrees(mu))
    top = d7.spacelike_check(_line([0.5] * 3, [0.0, 0.5, 1.0], M0, [0.0, 0.2, math.radians(61.0)]))
    assert not top["spacelike"] and top["at_segment"] == 1
    assert top["min_margin_deg"] == pytest.approx(90.0 - 61.0 - math.degrees(mu))
    assert not d7.spacelike_check(_line([0.5] * 3, [0.0, 0.5, 0.5], M0, [0.0] * 3))["spacelike"]


def test_d7_gate_decision_edges():
    ref = {"cf_vac": 1.5, "mdot_exit": 2.0, "exit_mbar": 2.78}
    ok = d7.gate_decision({"cf_vac": 1.5 * (1 + 0.99e-4), "mdot_exit": 2.0 * (1 - 0.99e-4), "exit_mbar": 2.78 + 4.99e-4},
                          ref)
    assert ok["status"] == "PASS" and all(ok["within"].values())
    assert ok["signed"]["mdot"] < 0 < ok["signed"]["cf"]
    for k, v in (("cf_vac", 1.5 * (1 + 1.01e-4)), ("mdot_exit", 2.0 * (1 + 1.01e-4)), ("exit_mbar", 2.78 - 5.01e-4)):
        bad = d7.gate_decision(dict(ref, **{k: v}), ref)
        assert bad["status"] == "FAIL" and sum(not x for x in bad["within"].values()) == 1
    assert d7.GATE_TOL == {"cf_rel": 1e-4, "mdot_rel": 1e-4, "mbar_abs": 5e-4}


def test_d7_status_rule_and_time_guard():
    assert d7.d7_status(None, None) == "UNAVAILABLE"
    assert d7.d7_status({"status": "UNAVAILABLE"}, None) == "UNAVAILABLE"
    assert d7.d7_status({"status": "FAIL"}, {"status": "AVAILABLE"}) == "FAIL"
    assert d7.d7_status({"status": "FAIL-TIMEOUT"}, None) == "FAIL"
    assert d7.d7_status({"status": "PASS"}, {"status": "AVAILABLE"}) == "PASS"
    assert d7.d7_status({"status": "PASS"}, {"status": "UNAVAILABLE_OSCILLATORY"}) == "FAIL"
    assert d7.d7_status({"status": "PASS"}, None) == "FAIL"
    assert d7.project_l4 is d5.project_l4 and d7.child_timeout is d5.child_timeout
    assert (d7.TOTAL_LIMIT_S, d7.PROJECTION_LIMIT_S) == (1680.0, 1500.0)
    assert d7.LADDER == (("R1", 33, 0.125), ("R2", 65, 0.0625), ("R3", 129, 0.03125), ("R4", 257, 0.015625))
    assert all(n - 1 == round(4.0 / h) for _, n, h in d7.LADDER)


_LSTAR = {"n_start": 128, "dtheta_kernel_deg": 0.03125}


def _d7_files(root, d6_n_rows=2415, plane_level=(128, 0.03125), plane_status="PASS", selected=True):
    import json
    root.mkdir(parents=True, exist_ok=True)
    lvs = [{"label": "L2", "n_start": 64, "dtheta_kernel_deg": 0.0625, "status": "COMPLETE", "n_rows": 1210,
            "values": {"mdot_start": 2.0709525, "cf_vac": 1.5795576}},
           {"label": "L3", "n_start": 128, "dtheta_kernel_deg": 0.03125, "status": "COMPLETE", "n_rows": 2415,
            "values": {"mdot_start": 2.0709504, "cf_vac": 1.5795819}}]
    nets = {d6.level_tag(v["n_start"], v["dtheta_kernel_deg"]): {"net": {"n_rows": v["n_rows"],
                                                                         "mdot_start": v["values"]["mdot_start"]}}
            for v in lvs}
    nets["n128_dt0p03125"]["net"]["n_rows"] = d6_n_rows
    d6dir = root / "d6"
    d6dir.mkdir()
    (d6dir / "result.json").write_text(json.dumps({"L_star": _LSTAR, "metrics": {"nozzleB": nets}}))
    d5p = root / "d5.json"
    d5p.write_text(json.dumps({"metrics": {"levels": lvs}}))
    r = np.linspace(0.0, 1.2, 11)
    plane = {"schema": d7.PLANE_SCHEMA, "status": plane_status, "selected_for_cfd1a": selected, "x_s_over_rt": 0.55,
             "r_over_rt": r.tolist(), "M": (1.5 + 0.1 * r).tolist(), "theta_rad": (0.2 * r).tolist(), "gamma": 1.23,
             "level": {"n_start": plane_level[0], "dtheta_kernel_deg": plane_level[1]},
             "mdot_plane_over_mdot_start": 0.9995}
    (d6dir / "moc_inflow_plane_nozzleB_n128_dt0p03125.json").write_text(json.dumps(plane))
    return d6dir, d5p


def test_d7_load_plane_admissibility(tmp_path):
    import json
    d6dir, _ = _d7_files(tmp_path / "ok")
    p = d6dir / "moc_inflow_plane_nozzleB_n128_dt0p03125.json"
    pl = d7.load_plane(p)
    assert pl["level"] == _LSTAR and pl["r"].size == 11 and pl["x_s"] == 0.55
    for i, kw in enumerate(({"plane_status": "FAIL"}, {"selected": False}, {"plane_status": "UNAVAILABLE"},
                            {"plane_status": "FAIL", "selected": False})):
        bad, _ = _d7_files(tmp_path / f"bad{i}", **kw)
        with pytest.raises(ValueError, match="not the PASS L\\* plane"):
            d7.load_plane(bad / "moc_inflow_plane_nozzleB_n128_dt0p03125.json")
    doc = json.loads(p.read_text())
    doc["schema"] = "raosim.moc_ext.moc_inflow_plane.v0"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="not a raosim"):
        d7.load_plane(p)


def test_d7_dataset_check():
    lv = {"label": "L3", **_LSTAR, "status": "COMPLETE", "n_rows": 2415, "values": {"mdot_start": 2.0709504}}
    net = {"n_rows": 2415, "mdot_start": 2.0709504}
    ok = d7.dataset_check(_LSTAR, lv, net, dict(_LSTAR))
    assert ok["consistent"] and ok["failed"] == [] and all(ok["checks"].values())
    cases = ((dict(lv, n_start=64), net, _LSTAR, ["d5_level_is_L_star"]),
             (dict(lv, dtheta_kernel_deg=0.0625), net, _LSTAR, ["d5_level_is_L_star"]),
             (dict(lv, status="FAIL"), net, _LSTAR, ["d5_level_complete"]),
             (lv, dict(net, n_rows=2414), _LSTAR, ["n_rows"]),
             (lv, dict(net, mdot_start=2.0709505), _LSTAR, ["mdot_start"]),
             (lv, net, {"n_start": 64, "dtheta_kernel_deg": 0.03125}, ["plane_level_is_L_star"]),
             (lv, net, {"n_start": 128, "dtheta_kernel_deg": 0.0625}, ["plane_level_is_L_star"]),
             (lv, net, None, ["plane_level_is_L_star"]),
             (lv, None, _LSTAR, ["n_rows", "mdot_start"]),
             (None, net, _LSTAR, ["d5_level_is_L_star", "d5_level_complete", "n_rows", "mdot_start"]))
    for a, b, c, failed in cases:
        res = d7.dataset_check(_LSTAR, a, b, c)
        assert not res["consistent"] and res["failed"] == failed


def test_d7_reference_level_picks_L_star(tmp_path, monkeypatch):
    d6dir, d5p = _d7_files(tmp_path)
    monkeypatch.setattr(d7, "D6_DIR", d6dir)
    monkeypatch.setattr(d7, "D5_RESULT", d5p)
    ls, lv, net = d7.reference_level()
    assert ls == _LSTAR and lv["label"] == "L3" and net == {"n_rows": 2415, "mdot_start": 2.0709504}
    assert d7.dataset_check(ls, lv, net, d7.load_plane(d7.plane_path(128, 0.03125))["level"])["consistent"]


def test_d7_recorded_reference_is_one_dataset():
    import json
    if not ((d7.D6_DIR / "result.json").exists() and d7.D5_RESULT.exists()):
        pytest.skip("r2_d5 / r2_d6 results not present")
    ls, lv, net = d7.reference_level()
    pl = d7.load_plane(d7.plane_path(ls["n_start"], ls["dtheta_kernel_deg"]))
    chk = d7.dataset_check(ls, lv, net, pl["level"])
    assert chk["consistent"], chk["failed"]
    p = R2 / "r2_d7" / "result.json"
    if p.exists():
        ref = json.load(open(p))["reference"]
        assert ref["L_star"] == ls and ref["d5_level"] == lv["label"] and ref["values"] == lv["values"]
        assert all(ref["d6_net_equals_d5_level"].values())
        assert {k: chk["checks"][k] for k in ref["d6_net_equals_d5_level"]} == ref["d6_net_equals_d5_level"]


def _run_d7_main(monkeypatch, d6dir, d5p):
    import signal
    calls = []

    def fake_run(label, n, dth, pfile, timeout):
        calls.append(label)
        return {"label": label, "n_plane": n, "dtheta_deg": dth, "status": "UNAVAILABLE", "complete": False,
                "stop_reason": "stub", "reason": "stub", "wall_time_s": 0.0}
    monkeypatch.setattr(d7, "D6_DIR", d6dir)
    monkeypatch.setattr(d7, "D5_RESULT", d5p)
    monkeypatch.setattr(d7, "run_level", fake_run)
    monkeypatch.setattr(d7, "write_result", lambda exp, script, t0, inputs, result, extra_scripts=(): result)
    old = signal.getsignal(signal.SIGALRM)
    try:
        res = d7.main()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return res, calls


def test_d7_main_refuses_mixed_dataset(tmp_path, monkeypatch):
    res, calls = _run_d7_main(monkeypatch, *_d7_files(tmp_path / "ok"))
    assert calls == ["R3", "R1", "R2", "R4"] and res["status"] == "UNAVAILABLE"
    assert res["reference"]["dataset_check"]["consistent"] and res["reference"]["d5_level"] == "L3"
    assert not res["hypotheses"]["D7a"]["detail"].get("refused")
    cases = (({"d6_n_rows": 2414}, ["n_rows"]), ({"plane_level": (64, 0.0625)}, ["plane_level_is_L_star"]),
             ({"plane_status": "FAIL"}, ["plane_level_is_L_star"]), ({"selected": False}, ["plane_level_is_L_star"]))
    for i, (kw, failed) in enumerate(cases):
        res, calls = _run_d7_main(monkeypatch, *_d7_files(tmp_path / f"bad{i}", **kw))
        det = res["hypotheses"]["D7a"]["detail"]
        assert calls == [] and res["status"] == "UNAVAILABLE" and res["hypotheses"]["D7a"]["result"] == "UNAVAILABLE"
        assert det["refused"] and res["reference"]["dataset_check"]["failed"] == failed and str(failed) in det["reason"]
        assert res["reference"]["d6_net_equals_d5_level"] == {k: k not in failed for k in ("n_rows", "mdot_start")}
        assert res["metrics"]["levels"] == [] and res["descriptive_not_criteria"]["other_levels_probe"] is None
        assert res["hypotheses"]["D7b"]["result"] is None and res["gci"] is None
        assert ("load_error" in res["plane"]) is ("plane_status" in kw or "selected" in kw)


def _levels(fn, wall=None, ex=None):
    out = []
    for lab, n, h in d5.LEVELS:
        f = fn(h)
        out.append({"label": lab, "status": "COMPLETE", "dtheta_kernel_deg": h,
                    "values": {"cf_vac": f, "mdot_exit": 2.07 * f / 1.58, "exit_mbar": 2.78 + (f - 1.58),
                               "wall_M": {f"{x:g}": 2.0 + x + (f - 1.58) for x in d5.WALL_X},
                               "exit_M": {f"{x:g}": 2.9 - x + (f - 1.58) for x in d5.EXIT_R_FRAC}}})
    return out


def test_d5_gci_step_second_order_series():
    from tests.experiments.nozzle import moc_ext_cfd_uncertainty as U
    tols = {"a": {"file_line": "x:1", "conv_tol": 1e-10}, "b": {"file_line": "x:2"}, "c": {"conv_tol": 1e-8}}
    assert d5.iteration_tolerance(tols) == 1e-8
    lv = _levels(lambda h: 1.58 + 0.01 * h * h)
    labels, h, series = d5.gci_series(lv + [{"label": "L5", "status": "FAIL"}])
    assert labels == ["L1", "L2", "L3", "L4"] and h == [0.125, 0.0625, 0.03125, 0.015625]
    assert series["mdot_exit_over_mdot_1d"][0] == "mdot"
    assert series["mdot_exit_over_mdot_1d"][1][0] == pytest.approx(2.07 * (1.58 + 0.01 / 64) / 1.58 / d4.mdot_1d_ideal(1.23))
    assert series["wall_M_x0.5"][0] == "mach_sample" and series["exit_mbar"][0] == "exit_mbar"
    g = d5.gci_step(lv, {"a": {"conv_tol": 1e-10}})
    cf = g["observables"]["cf_vac"]
    assert g["policy_sha256"] == U.POLICY_SHA256 and cf["status"] == "AVAILABLE"
    assert cf["f_fine_to_coarse"][0] == pytest.approx(1.58 + 0.01 * 0.015625 ** 2)
    assert all(p == pytest.approx(2.0, abs=1e-8) for p in cf["p_triplets"]) and cf["agree_eligible"]
    e21 = 0.01 * (0.03125 ** 2 - 0.015625 ** 2)
    assert cf["U_abs"] == pytest.approx(1.25 * e21 / 3.0, rel=1e-8)
    assert cf["phi_ext21"] == pytest.approx(1.58, abs=1e-12)
    assert cf["iteration_error_abs"] == pytest.approx(1e-10 * cf["f_fine_to_coarse"][-1])
    assert d5.h5_decisions(cf, True) == ("PASS", "PASS")
    assert d5.h5_decisions(cf, False)[0] == "FAIL"
    big = d5.gci_step(_levels(lambda h: 1.0 + 20.0 * h * h), {"a": {"conv_tol": 1e-10}})["observables"]["cf_vac"]
    assert big["status"] == "AVAILABLE" and big["U_rel"] > 1e-3 and d5.h5_decisions(big, True) == ("PASS", "FAIL")
    sgn = {0.125: 1.0, 0.0625: -1.0, 0.03125: 1.0, 0.015625: -1.0}
    osc = d5.gci_step(_levels(lambda h: 1.58 + sgn[h] * 1e-4 * h), {"a": {"conv_tol": 1e-10}})
    o = osc["observables"]["cf_vac"]
    assert o["status"] == "UNAVAILABLE_OSCILLATORY"
    assert d5.h5_decisions(o, True)[0] == "FAIL" and d5.h5_decisions(o, True)[1].startswith("NOT_TESTABLE")
    first = d5.gci_step(_levels(lambda h: 1.58 + 1e-3 * h), {"a": {"conv_tol": 1e-10}})["observables"]["cf_vac"]
    assert first["status"] == "AVAILABLE" and first["p_fine_triplet"] == pytest.approx(1.0, abs=1e-8)
    assert not first["agree_eligible"] or abs(first["p_fine_triplet"] - 2) <= 0.5
    flat = d5.gci_step(_levels(lambda h: 1.58), {"a": {"conv_tol": 1e-10}})["observables"]["cf_vac"]
    assert flat["status"] == "UNAVAILABLE_ZERO_DIFFERENCE"
    assert d5.ladder_gci([1.0, 1.1], [0.1, 0.05], "cf_vac", 1e-10)["status"] == "UNAVAILABLE"


def test_d5_recorded_gci_matches_code():
    import json
    p = R2 / "r2_d5" / "result.json"
    if not p.exists():
        pytest.skip("r2_d5 result not present")
    res = json.load(open(p))
    if not isinstance(res.get("gci"), dict) or "observables" not in res["gci"]:
        pytest.skip("r2_d5 GCI step not run")
    g = d5.gci_step(res["metrics"]["levels"], res["configuration"]["iteration_error_source"])
    for k, v in g["observables"].items():
        rec = res["gci"]["observables"][k]
        assert rec["status"] == v["status"] and rec["triplet_status"] == v["triplet_status"]
        assert rec["U_rel"] == v["U_rel"] and rec["p_triplets"] == v["p_triplets"]
    a, b = d5.h5_decisions(g["observables"]["cf_vac"], res["metrics"]["raw_sequences"]["cf_vac"]["raw_monotone"])
    assert (res["hypotheses"]["H5a"]["result"], res["hypotheses"]["H5b"]["result"]) == (a, b)


def test_d7_recorded_gate_matches_code():
    import json
    p = R2 / "r2_d7" / "result.json"
    if not p.exists():
        pytest.skip("r2_d7 result not present")
    res = json.load(open(p))
    gate = res["hypotheses"]["D7a"]["detail"]
    lv = next(v for v in res["metrics"]["levels"] if v["label"] == d7.GATE_LABEL)
    if lv.get("status") == "COMPLETE":
        again = d7.gate_decision(lv["values"], res["reference"]["values"])
        assert again["status"] == gate["status"] and again["differences"] == gate["differences"]
    cf = (res.get("gci") or {}).get("observables", {}).get("cf_vac")
    assert d7.d7_status(gate, cf) == res["status"]
