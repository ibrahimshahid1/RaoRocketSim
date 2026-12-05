"""Tests of the opt-in CFDX extraction module (rev2 work package B2; research code, not library).

Exact and synthetic cases only; never runs OpenFOAM. Synthetic files follow the OpenFOAM-13 layouts cited in
moc_ext_cfd_extract.SOURCE_EVIDENCE; runtime output is confirmed only by the user's CFD0 dry run.
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from lrekit.paths import repository_root as _repository_root

ROOT = Path(_repository_root())
_NOZ = ROOT / "tests" / "experiments" / "nozzle"


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _NOZ / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


U = _load("moc_ext_cfd_uncertainty")
X = _load("moc_ext_cfd_extract")
R_AIR = 287.0
H = math.radians(2.5)


def faces(W, nm, kind):
    C = X.polygon_centres(W["points"], W[nm])
    Sf = X.polygon_area_vectors(W["points"], W[nm])
    return C, X.orient_outward(kind, C, Sf)[0]


def face_set(W, nm, kind, state, identity=None):
    C, Sf = faces(W, nm, kind)
    p, T, rho, U_ = state(C)
    idn = identity or X.SurfaceIdentity("exit_plane" if nm == "outlet" else "other", patch=nm)
    return X.FaceData(nm, idn, C, Sf, p, T, rho, U_)


# --------------------------------------------------------------------------- geometry and quadrature (exact)
def test_closed_wedge_surface_sums_to_zero():
    x = np.linspace(-1.0, 2.0, 37)
    r = 1.0 + 0.3 * np.cos(2.0 * x) + 0.1 * x
    W = X.wedge_sector_faces(x, r, H, 5, 7)
    tot = np.zeros(3)
    scale = 0.0
    for nm, kind in (("inlet", "inlet"), ("outlet", "outlet"), ("wall", "wall"), ("wedge_minus", "wedge"),
                     ("wedge_plus", "wedge")):
        _, Sf = faces(W, nm, kind)
        tot += Sf.sum(axis=0)
        scale = max(scale, np.abs(Sf).sum())
    assert np.all(np.abs(tot) <= 1e-12 * scale)
    sets = []
    for nm in ("inlet", "outlet", "wall"):
        C, Sf = faces(W, nm, nm)
        sets.append(X.FaceData(nm, X.SurfaceIdentity("other", patch=nm), C, Sf, np.ones(len(C))))
    assert abs(X.closure_x(*sets)["relative"]) <= 1e-12


def test_uniform_pressure_wedge_wall():
    x = np.linspace(0.0, 2.0, 41)
    r = 1.0 + 0.25 * x ** 1.5
    W = X.wedge_sector_faces(x, r, H)
    C, Sf = faces(W, "wall", "wall")
    p = 3.7e5
    wall = X.FaceData("wall", X.SurfaceIdentity("other", patch="wall"), C, Sf, np.full(len(C), p))
    exact = -p * (r[-1] ** 2 - r[0] ** 2) * math.sin(2 * H) / 2.0
    assert abs(X.wall_force_x(wall) / exact - 1.0) <= 1e-12
    er = C[:, 1:3] / np.linalg.norm(C[:, 1:3], axis=1)[:, None]
    assert np.all(np.einsum("ij,ij->i", Sf[:, 1:3], er) > 0)
    assert abs(Sf[:, 0].sum() - (r[0] ** 2 - r[-1] ** 2) * math.sin(2 * H) / 2.0) <= 1e-12 * np.abs(Sf).sum()


def test_uniform_axial_flow_exact_mdot_and_J():
    R, rho, u, p = 0.8, 1.3, 610.0, 2.2e5
    x = np.linspace(0.0, 1.0, 5)
    W = X.wedge_sector_faces(x, np.full(5, R), H, 6, 6)
    state = lambda C: (np.full(len(C), p), np.full(len(C), p / (rho * R_AIR)), np.full(len(C), rho),
                       np.tile([u, 0.0, 0.0], (len(C), 1)))
    fi, fo = face_set(W, "inlet", "inlet", state), face_set(W, "outlet", "outlet", state)
    A = R * R * math.sin(2 * H) / 2.0
    assert abs(X.mass_flow(fo) / (rho * u * A) - 1.0) <= 1e-12
    assert abs(X.mass_flow(fi) / (-rho * u * A) - 1.0) <= 1e-12
    assert abs(X.momentum_flux_x(fo) / ((rho * u * u + p) * A) - 1.0) <= 1e-12
    assert abs(X.momentum_flux_x(fi) / (-(rho * u * u + p) * A) - 1.0) <= 1e-12


# --------------------------------------------------------------------------- quasi-1-D C-D control volume
G = 1.23
RG = X.R_UNIVERSAL / 28.96
P0, T0 = 1.0e6, 3000.0
D3 = (3.973 - 4 * 1.5) / 12.0
C2 = 1.5 + D3


def area(x):
    return 1.0 + C2 * x * x + D3 * x ** 3


def mach_from_area(eps, sup, g=G):
    f = lambda M: (1 / M) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * M * M)) ** ((g + 1) / (2 * (g - 1))) - eps
    lo, hi = (1.0, 50.0) if sup else (1e-9, 1.0)
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if (f(lo) > 0) == (f(m) > 0):
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def q1d_state(C):
    M = np.array([mach_from_area(area(x), x > 0) if area(x) > 1 + 1e-15 else 1.0 for x in C[:, 0]])
    t = 1 / (1 + 0.5 * (G - 1) * M * M)
    T = T0 * t
    p = P0 * t ** (G / (G - 1))
    rho = p / (RG * T)
    u = M * np.sqrt(G * RG * T)
    return p, T, rho, np.c_[u, 0 * u, 0 * u]


def q1d_balance(n):
    x = np.linspace(-1.0, 2.0, n + 1)
    W = X.wedge_sector_faces(x, np.sqrt(area(x)), H, 4, 4)
    fi, fo, fw = (face_set(W, nm, nm, q1d_state) for nm in ("inlet", "outlet", "wall"))
    return X.control_volume_balance(fi, fo, fw, p0_pa=P0, A_star_wedge_m2=0.5 * math.sin(2 * H),
                                    divergent_mask=fw.centre_m[:, 0] > 0)


def test_q1d_cd_control_volume_identity():
    assert area(-1.0) == pytest.approx(2.5) and area(2.0) == pytest.approx(4.973)
    res = [q1d_balance(n) for n in (25, 50, 100, 200)]
    r = [abs(c["residual_norm"]) for c in res]
    assert all(b < a / 3.0 for a, b in zip(r[:-1], r[1:]))
    fine = res[-1]
    quad = abs(fine["residual_norm"])
    assert abs(fine["J_in_norm"] - 2.587) <= 5e-4 + quad
    assert abs(fine["J_out_norm"] - 1.633) <= 5e-4 + quad
    assert abs(fine["W_x_norm"] - 0.954) <= 5e-4 + quad
    assert abs(fine["cf_vac_cross_check"] - fine["cf_vac_outlet"]) <= quad + 1e-12
    off = fine["rev1_form_J_in_plus_W_x"] - fine["J_out_norm"]
    assert abs(off - 2.0 * fine["W_x_norm"]) <= 2 * quad
    assert fine["W_x_divergent_norm"] < 0 < fine["W_x_convergent_norm"]
    assert fine["mass_imbalance"] <= 1e-12


# --------------------------------------------------------------------------- exit plane and surface identity
GE = 1.23


def profile(r_over_R):
    return 2.5 + 0.4 * r_over_R ** 2, 0.2 * r_over_R


def mbar_reference(R=1.0):
    from scipy.integrate import quad
    def parts(r):
        M, th = profile(r / R)
        t = 1 / (1 + 0.5 * (GE - 1) * M * M)
        w = t ** (1 / (GE - 1)) * M * math.sqrt(t) * math.cos(th) * r
        return M * w, w
    num = quad(lambda r: parts(r)[0], 0.0, R, epsabs=1e-14, epsrel=1e-13)[0]
    den = quad(lambda r: parts(r)[1], 0.0, R, epsabs=1e-14, epsrel=1e-13)[0]
    return num / den


def moc_profile(n, kind="exit_plane", x_e=2.0, dx=0.0, R=1.0):
    r = np.linspace(0.0, R, n)
    M, th = profile(r / R)
    x = np.full(n, x_e)
    x[n // 2] += dx
    return X.MocProfile(x, r, M, th, 1.0, X.SurfaceIdentity(kind, x_m=x_e if kind == "exit_plane" else None))


def test_exit_plane_mbar_moc_profile():
    ref = mbar_reference()
    out = X.exit_plane_functionals_moc(moc_profile(2001), x_e_m=2.0, gamma=GE, p0_pa=P0, T0_k=T0,
                                       R_J_per_kgK=RG)
    assert out["status"] == X.AVAILABLE and abs(out["Mbar"] - ref) <= 1e-6
    n = 101
    uni = X.MocProfile(np.full(n, 2.0), np.linspace(0, 1, n), np.full(n, 2.7), np.zeros(n), 1.0,
                       X.SurfaceIdentity("exit_plane", x_m=2.0))
    assert X.exit_plane_functionals_moc(uni, x_e_m=2.0, gamma=GE)["Mbar"] == pytest.approx(2.7, abs=1e-14)


def test_exit_plane_mbar_cfd_faces():
    ref = mbar_reference()
    gas = X.GasModel.constant_gamma(GE, RG)
    x = np.array([0.0, 2.0])
    W = X.wedge_sector_faces(x, np.array([1.0, 1.0]), H, 1, 400)

    # flat wedge faces span y in [0, R cos h]; the fixture maps r = y / cos h so the face sum targets the
    # circular-sector integral (an unmapped profile is off by the wedge cos h factor, about 3e-4 here)
    def state(C, uniform=False):
        r = np.linalg.norm(C[:, 1:3], axis=1) / math.cos(H)
        M, th = (np.full(len(C), 2.7), np.zeros(len(C))) if uniform else profile(r)
        t = 1 / (1 + 0.5 * (GE - 1) * M * M)
        T = T0 * t
        p = P0 * t ** (GE / (GE - 1))
        V = M * np.sqrt(GE * RG * T)
        er = C[:, 1:3] / np.linalg.norm(C[:, 1:3], axis=1)[:, None]
        U_ = np.c_[V * np.cos(th), (V * np.sin(th))[:, None] * er]
        return p, T, p / (RG * T), U_

    out = X.exit_plane_mbar_cfd(face_set(W, "outlet", "outlet", state), gas, x_e_m=2.0)
    assert out["status"] == X.AVAILABLE and abs(out["Mbar"] - ref) <= 1e-5
    uni = X.exit_plane_mbar_cfd(face_set(W, "outlet", "outlet", lambda C: state(C, True)), gas, x_e_m=2.0)
    assert uni["Mbar"] == pytest.approx(2.7, abs=1e-12) and uni["max_abs_x_minus_xE_m"] <= 1e-15


def test_surface_identity_mismatch():
    cde = X.exit_plane_functionals_moc(moc_profile(201, kind="cde"), x_e_m=2.0, gamma=GE)
    assert cde["status"] == X.UNAVAILABLE_SURFACE_MISMATCH
    off = X.exit_plane_functionals_moc(moc_profile(201, dx=1e-6), x_e_m=2.0, gamma=GE)
    assert off["status"] == X.UNAVAILABLE_SURFACE_MISMATCH
    near = X.exit_plane_functionals_moc(moc_profile(201, dx=5e-10), x_e_m=2.0, gamma=GE)
    assert near["status"] == X.AVAILABLE
    W = X.wedge_sector_faces(np.array([0.0, 2.0]), np.array([1.0, 1.0]), H, 3, 3)
    st = lambda C: (np.full(len(C), 1e5), np.full(len(C), 300.0), np.full(len(C), 1.0),
                    np.tile([600.0, 0, 0], (len(C), 1)))
    gas = X.GasModel.constant_gamma(1.4, R_AIR)
    wrong = face_set(W, "inlet", "inlet", st, X.SurfaceIdentity("exit_plane", patch="inlet"))
    assert X.exit_plane_mbar_cfd(wrong, gas)["status"] == X.UNAVAILABLE_SURFACE_MISMATCH
    other = face_set(W, "outlet", "outlet", st, X.SurfaceIdentity("cde", polyline_sha256="0" * 64))
    assert X.exit_plane_mbar_cfd(other, gas)["status"] == X.UNAVAILABLE_SURFACE_MISMATCH


def test_cde_diagnostic_is_separate_and_identity_checked():
    gas = X.GasModel.constant_gamma(1.4, R_AIR)
    xs, ys = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0.0, 1.0, 21), indexing="ij")
    C = np.c_[xs.ravel(), ys.ravel(), 0 * xs.ravel()]
    n = len(C)
    T = np.full(n, 250.0)
    V = 2.2 * math.sqrt(1.4 * R_AIR * 250.0)
    cells = X.CellData(C, np.tile([V, 0, 0], (n, 1)), np.full(n, 1e5), np.zeros((n, 3)), T_k=T)
    poly = np.array([[0.4, 0.05], [0.55, 0.5], [0.7, 0.95]])
    good = X.SurfaceIdentity("cde", polyline_sha256=X.sha256_array(poly))
    out = X.cde_mbar_diagnostic(cells, gas, poly, good, rho_kg_m3=np.full(n, 1.2))
    assert out["status"] == X.AVAILABLE and out["Mbar_cde"] == pytest.approx(2.2, rel=1e-12)
    assert out["name"].endswith("diagnostic")
    bad = X.cde_mbar_diagnostic(cells, gas, poly, X.SurfaceIdentity("exit_plane", x_m=1.0), rho_kg_m3=np.ones(n))
    assert bad["status"] == X.UNAVAILABLE_SURFACE_MISMATCH


# --------------------------------------------------------------------------- gas model and inlet stagnation
SYN_NASA7 = dict(Tlow=200.0, Tcommon=1000.0, Thigh=6000.0,
                 low=[3.3, 1.2e-3, -4.0e-7, 6.0e-11, -3.0e-15, -1.0e3, 4.0],
                 high=[3.9, 6.0e-4, -1.5e-7, 2.0e-11, -1.0e-15, -1.2e3, 2.0])


def test_gas_models():
    cg = X.GasModel.constant_gamma(1.23, RG)
    flat = X.GasModel.from_manifest(dict(model="nasa7_frozen", R_J_per_kgK=RG, nasa7=dict(
        Tlow=200.0, Tcommon=1000.0, Thigh=6000.0, low=[1.23 / 0.23, 0, 0, 0, 0, 0, 0],
        high=[1.23 / 0.23, 0, 0, 0, 0, 0, 0])))
    T = np.array([300.0, 999.0, 1000.0, 2500.0, 4000.0])
    for f in ("cp", "h", "s0", "gamma_of", "a"):
        assert np.allclose(getattr(flat, f)(T), getattr(cg, f)(T), rtol=1e-13, atol=0)
    g = X.GasModel.from_manifest(dict(model="nasa7_frozen", molWeight_kg_per_kmol=28.96, nasa7=SYN_NASA7))
    a = np.array(SYN_NASA7["high"])
    Tq = 2500.0
    assert g.cp(Tq) == pytest.approx(g.R_J_per_kgK * sum(a[k] * Tq ** k for k in range(5)), rel=1e-14)
    lo = np.array(SYN_NASA7["low"])
    assert g.cp(999.0) == pytest.approx(g.R_J_per_kgK * sum(lo[k] * 999.0 ** k for k in range(5)), rel=1e-14)
    assert g.mach([[700.0, 0.0, 0.0]], [2000.0])[0] == pytest.approx(700.0 / float(g.a(2000.0)), rel=1e-14)
    with pytest.raises(ValueError):
        X.Nasa7(1000.0, 900.0, 3000.0, tuple(lo), tuple(a))
    with pytest.raises(ValueError):
        X.GasModel.constant_gamma(1.0, RG)


@pytest.mark.parametrize("model", ["constant_gamma", "nasa7_frozen"])
def test_realised_inlet_stagnation(model):
    gas = (X.GasModel.constant_gamma(1.23, RG) if model == "constant_gamma" else
           X.GasModel.from_manifest(dict(model="nasa7_frozen", R_J_per_kgK=RG, nasa7=SYN_NASA7)))
    T0_, p0_ = 3100.0, 2.0e6
    V = np.linspace(50.0, 400.0, 6)
    T = gas.T_from_h(gas.h(np.full(6, T0_)) - 0.5 * V * V, np.full(6, T0_))
    p = p0_ * np.exp(-(gas.s0(np.full(6, T0_)) - gas.s0(T)) / gas.R_J_per_kgK)
    x = np.array([-1.0, 0.0])
    W = X.wedge_sector_faces(x, np.array([1.5, 1.0]), H, 6, 1)
    C, Sf = faces(W, "inlet", "inlet")
    U_ = np.c_[V, 0 * V, 0 * V]
    inlet = X.FaceData("inlet", X.SurfaceIdentity("other", patch="inlet"), C, Sf, p, T, p / (RG * T), U_)
    out = X.realised_inlet_stagnation(inlet, gas, p0_ref_pa=p0_, T0_ref_k=T0_)
    assert out["T0_max_rel_dev"] <= 1e-12 and out["p0_max_rel_dev"] <= 1e-11
    assert out["p0_mass_avg_pa"] == pytest.approx(p0_, rel=1e-11) and out["T_in_gas_range"]


def test_typed_data_validation():
    idn = X.SurfaceIdentity("other")
    with pytest.raises(ValueError):
        X.FaceData("wall", idn, np.zeros((2, 3)), np.ones((2, 3)), [1.0, -1.0])
    with pytest.raises(ValueError):
        X.FaceData("wall", idn, np.zeros((2, 3)), np.ones((2, 3)), [1.0, np.nan])
    with pytest.raises(ValueError):
        X.FaceData("wall", idn, np.zeros((1, 3)), np.zeros((1, 3)), [1.0])
    with pytest.raises(ValueError):
        X.SurfaceIdentity("throat")
    with pytest.raises(ValueError):
        X.MocProfile([1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.0], 1.0, X.SurfaceIdentity("exit_plane"))


# --------------------------------------------------------------------------- shock sensor
def nu(M, g):
    return math.sqrt((g + 1) / (g - 1)) * math.atan(math.sqrt((g - 1) / (g + 1) * (M * M - 1))) - math.atan(
        math.sqrt(M * M - 1))


def pm_fan(n, reverse=False, g=1.4, M1=1.5, turn_deg=15.0):
    """Centred Prandtl-Meyer expansion about the origin, sampled on a window away from the singular centre;
    reverse=True flips U, giving a smooth simple compression (steady Euler is invariant under U -> -U)."""
    dth = math.radians(turn_deg)
    nu1 = nu(M1, g)
    lo, hi = M1, 10.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if nu(m, g) - nu1 < dth else (lo, m)
    M2 = 0.5 * (lo + hi)
    psi1, psi2 = math.asin(1 / M1), -dth + math.asin(1 / M2)
    xs, ys = np.linspace(-0.6, 1.4, n), np.linspace(0.4, 1.4, (n + 1) // 2)
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
    psi = np.arctan2(Yg, Xg)
    M, th = np.full(Xg.shape, M1), np.zeros(Xg.shape)
    for idx in np.ndindex(Xg.shape):
        ps = psi[idx]
        if ps <= psi2:
            M[idx], th[idx] = M2, -dth
        elif ps < psi1:
            a, b = M1, M2
            for _ in range(80):
                m = 0.5 * (a + b)
                a, b = (m, b) if -(nu(m, g) - nu1) + math.asin(1 / m) > ps else (a, m)
            M[idx] = 0.5 * (a + b)
            th[idx] = -(nu(M[idx], g) - nu1)
    t = 1 / (1 + 0.5 * (g - 1) * M * M)
    T, p = 300.0 * t, 1e5 * t ** (g / (g - 1))
    V = (-1.0 if reverse else 1.0) * M * np.sqrt(g * R_AIR * T)
    gx, gy = np.gradient(p, xs[1] - xs[0], ys[1] - ys[0], edge_order=2)
    C = np.stack([Xg, Yg, 0 * Xg], -1).reshape(-1, 3)
    U_ = np.stack([V * np.cos(th), V * np.sin(th), 0 * V], -1).reshape(-1, 3)
    cells = X.CellData(C, U_, p.ravel(), np.stack([gx, gy, 0 * gx], -1).reshape(-1, 3), T_k=T.ravel())
    hh, rr = xs[1] - xs[0], np.hypot(Xg, Yg)
    inner = ((psi < psi1 - 2.5 * hh / rr) & (psi > psi2 + 2.5 * hh / rr)).ravel()
    return cells, Xg.shape, inner


GAS_AIR = X.GasModel.constant_gamma(1.4, R_AIR)


def test_prandtl_meyer_expansion_no_region():
    cells, shp, inner = pm_fan(81)
    fam = X.shock_sensor_family(cells, p0_pa=1e5, rt_m=1.0, edges=X.adjacency_structured(shp), gas=GAS_AIR)
    assert fam["taus"] == [0.025, 0.05, 0.1]
    for run in fam["runs"]:
        assert run["n_regions"] == 0 and run["Mn_max"] < 0
    mn, _, _ = X.normal_mach(cells, GAS_AIR)
    assert np.nanmax(np.abs(mn[inner] + 1.0)) <= 1e-2


def test_smooth_simple_compression_mn_near_one_and_reported():
    errs = []
    for n in (41, 81, 161):
        cells, shp, inner = pm_fan(n, reverse=True)
        mn, _, _ = X.normal_mach(cells, GAS_AIR)
        errs.append(float(np.nanmax(np.abs(mn[inner] - 1.0))))
    assert errs[-1] <= 1e-2 and errs[-1] < errs[0]
    fam = X.shock_sensor_family(cells, p0_pa=1e5, rt_m=1.0, edges=X.adjacency_structured(shp), gas=GAS_AIR)
    assert all("n_regions" in r for r in fam["runs"])
    assert fam["gradient_histogram"]["role"].startswith("diagnostic")


def test_uniform_flow_is_refused():
    n = 50
    C = np.c_[np.linspace(0, 1, n), np.full(n, 0.5), np.zeros(n)]
    cells = X.CellData(C, np.tile([700.0, 0, 0], (n, 1)), np.full(n, 1e5), np.zeros((n, 3)), T_k=np.full(n, 300.0))
    edges = np.c_[np.arange(n - 1), np.arange(1, n)]
    run = X.shock_regions(cells, p0_pa=1e5, rt_m=1.0, tau=0.05, edges=edges, gas=GAS_AIR)
    assert run["status"] == "REFUSED_NO_GRADIENT" and run["n_regions"] == 0 and run["n_refused"] == n


def tanh_shock(nx, ny=20, width_cells=3.0, M1=2.0, g=1.4, shift=0.37):
    h = 1.0 / nx
    x, y = (np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h
    xsh = 0.5 + shift * h
    delta = width_cells * h / (2 * math.atanh(0.8))
    p1, rho1 = 1e5, 1.0
    u1 = M1 * math.sqrt(g * p1 / rho1)
    p2 = p1 * (1 + 2 * g / (g + 1) * (M1 * M1 - 1))
    rho2 = rho1 * (g + 1) * M1 * M1 / ((g - 1) * M1 * M1 + 2)
    u2 = u1 * rho1 / rho2
    s = 0.5 * (1 + np.tanh((x - xsh) / delta))
    p, rho, u = p1 + (p2 - p1) * s, rho1 + (rho2 - rho1) * s, u1 + (u2 - u1) * s
    Xg, Yg = np.meshgrid(x, y, indexing="ij")
    P = np.repeat(p[:, None], ny, 1)
    gx, gy = np.gradient(P, h, h, edge_order=2)
    C = np.stack([Xg, Yg, 0 * Xg], -1).reshape(-1, 3)
    UU = np.repeat(u[:, None], ny, 1)
    TT = np.repeat((p / (rho * R_AIR))[:, None], ny, 1)
    cells = X.CellData(C, np.stack([UU, 0 * UU, 0 * UU], -1).reshape(-1, 3), P.ravel(),
                       np.stack([gx, gy, 0 * gx], -1).reshape(-1, 3), T_k=TT.ravel())
    p01 = p1 * (1 + 0.5 * (g - 1) * M1 * M1) ** (g / (g - 1))
    return cells, Xg.shape, p01, xsh, h


@pytest.mark.parametrize("nx", [50, 200])
def test_captured_normal_shock_one_region_within_one_cell(nx):
    cells, shp, p01, xsh, h = tanh_shock(nx)
    fam = X.shock_sensor_family(cells, p0_pa=p01, rt_m=1.0, edges=X.adjacency_structured(shp), gas=GAS_AIR)
    for run in fam["runs"]:
        assert run["n_regions"] == 1
        reg = run["regions"][0]
        assert reg["extent_x_m"][0] - 0.5 * h <= xsh <= reg["extent_x_m"][1] + 0.5 * h
        assert abs(reg["centroid_xr_m"][0] - xsh) <= h
        assert reg["max_Mn"] >= 1.0
    assert fam["dominant_centroid_spread_m"] <= h


def q1d_throat_field(nx=250, nr=10, k=1.0):
    xs = (np.arange(nx) + 0.5) * (2.5 / nx) - 1.0
    rs = (np.arange(nr) + 0.5) / nr
    M = np.array([mach_from_area(1 + k * x * x, x > 0) for x in xs])
    t = 1 / (1 + 0.5 * (G - 1) * M * M)
    T, p = T0 * t, P0 * t ** (G / (G - 1))
    u = M * np.sqrt(G * RG * T)
    Xg, Rg_ = np.meshgrid(xs, rs, indexing="ij")
    P = np.repeat(p[:, None], nr, 1)
    gx, gy = np.gradient(P, xs[1] - xs[0], rs[1] - rs[0], edge_order=2)
    UU = np.repeat(u[:, None], nr, 1)
    cells = X.CellData(np.stack([Xg, Rg_, 0 * Xg], -1).reshape(-1, 3), np.stack([UU, 0 * UU, 0 * UU], -1).reshape(-1, 3),
                       P.ravel(), np.stack([gx, gy, 0 * gx], -1).reshape(-1, 3), T_k=np.repeat(T[:, None], nr, 1).ravel())
    return cells, Xg.shape


def test_transonic_throat_signed_sensor_refuses_contrast_flags():
    cells, shp = q1d_throat_field()
    gas = X.GasModel.constant_gamma(G, RG)
    mn, _, _ = X.normal_mach(cells, gas)
    it = int(np.argmin(np.abs(cells.centre_m[:, 0])))
    assert abs(mn[it] + 1.0) <= 1e-2
    assert np.nanmax(mn) <= 0.0
    E = X.adjacency_structured(shp)
    signed = X.shock_sensor_family(cells, p0_pa=P0, rt_m=1.0, edges=E, gas=gas)
    assert all(r["n_regions"] == 0 for r in signed["runs"])
    contrast = X.shock_sensor_family(cells, p0_pa=P0, rt_m=1.0, edges=E, gas=gas, criterion="abs")
    assert all(r["n_regions"] >= 1 and "contrast" in r["criterion"] for r in contrast["runs"])


def test_sound_speed_from_mach_field_matches_gas_model():
    cells, shp, p01, xsh, h = tanh_shock(50)
    a = GAS_AIR.a(cells.T_k)
    viaMa = X.CellData(cells.centre_m, cells.U_m_s, cells.p_pa, cells.gradp_pa_per_m,
                       Ma=np.linalg.norm(cells.U_m_s, axis=1) / a)
    m1, _, s1 = X.normal_mach(cells, GAS_AIR)
    m2, _, s2 = X.normal_mach(viaMa)
    assert s1 != s2 and np.allclose(np.nan_to_num(m1), np.nan_to_num(m2), rtol=1e-12, atol=0)


def test_adjacency_helpers():
    owner = np.array([0, 1, 0, 1, 2])
    neigh = np.array([1, 2])
    assert X.adjacency_from_owner_neighbour(owner, neigh).tolist() == [[0, 1], [1, 2]]
    lab = X.connected_components(4, np.array([[0, 1], [2, 3]]), np.array([True, True, True, False]))
    assert lab.tolist()[:2] == [0, 0] and lab[2] == 1 and lab[3] == -1
    xs, ys = np.meshgrid(np.arange(5.0), np.arange(4.0), indexing="ij")
    C = np.c_[xs.ravel(), ys.ravel(), 0 * xs.ravel()]
    e = X.adjacency_from_centres(C, max_edge_m=1.01)
    assert len(e) == len(X.adjacency_structured((5, 4)))


# --------------------------------------------------------------------------- readers
def test_vtk_ascii_and_binary_round_trip(tmp_path):
    x = np.linspace(0.0, 2.0, 21)
    r = 1.0 + 0.2 * x * x
    W = X.wedge_sector_faces(x, r, H)
    wall_faces = W["wall"]
    used = sorted({i for f in wall_faces for i in f})
    remap = {old: k for k, old in enumerate(used)}
    pts = W["points"][used]
    fcs = [[remap[i] for i in f] for f in wall_faces]
    nf = len(fcs)
    p = np.linspace(2e5, 5e4, nf)
    Uv = np.c_[np.linspace(800, 1500, nf), np.linspace(10, 50, nf), np.zeros(nf)]
    for binary in (False, True):
        path = X.write_vtk_polydata(tmp_path / f"wall_{binary}.vtk", pts, fcs,
                                    {"p": p, "T": np.full(nf, 2000.0), "rho": np.full(nf, 0.3), "U": Uv},
                                    binary=binary)
        v = X.read_vtk_polydata(path)
        assert v.ok and v.encoding == ("BINARY" if binary else "ASCII") and v.title == "sampleSurface"
        res = v.value_rel_resolution
        assert len(v.faces) == nf and v.points_m.shape == pts.shape
        assert np.allclose(v.points_m, pts, rtol=2 * res, atol=2 * res)
        assert np.allclose(v.cell_data["p"], p, rtol=2 * res, atol=0)
        assert np.allclose(v.cell_data["U"], Uv, rtol=2 * res, atol=2 * res * 1500)
        idn = X.SurfaceIdentity("other", patch="wall")
        wall = X.face_data_from_vtk(v, "wall", idn)
        table = {"status": X.AVAILABLE, "Sf_m2": faces(W, "wall", "wall")[1],
                 "centre_m": faces(W, "wall", "wall")[0], "r_a_m": r[:-1], "r_b_m": r[1:]}
        tol = X.vtk_tolerances(v)
        cmp_ = X.compare_wall_faces(wall, table, area_rel_tol=tol["area_rel_tol"], centre_tol_m=tol["centre_tol_m"],
                                    half_angle_rad=H)
        assert cmp_["status"] == "PASS", cmp_
        assert cmp_["max_dSf_over_max_Sf"] <= 0.25 * tol["area_rel_tol"]
        assert cmp_["sum_Sf_x_analytic"] == pytest.approx(cmp_["sum_Sf_x_table"], rel=1e-12)
        shuffled = X.FaceData("wall", idn, wall.centre_m[::-1], wall.Sf_m2[::-1], wall.p_pa[::-1])
        assert X.compare_wall_faces(shuffled, table, area_rel_tol=tol["area_rel_tol"],
                                    centre_tol_m=tol["centre_tol_m"])["status"] == "FAIL"
        flipped = X.FaceData("wall", idn, wall.centre_m, -wall.Sf_m2, wall.p_pa)
        assert not X.compare_face_table(flipped, table["Sf_m2"], table["centre_m"], **{
            k: tol[k] for k in ("area_rel_tol", "centre_tol_m")})["orientation_matches"]
    text = (tmp_path / "wall_False.vtk").read_bytes()
    (tmp_path / "cut.vtk").write_bytes(text[: len(text) // 2])
    cut = X.read_vtk_polydata(tmp_path / "cut.vtk")
    assert cut.status == X.UNAVAILABLE and "partial" in cut.reason
    k = text.index(b"CELL_DATA")
    (tmp_path / "noblock.vtk").write_bytes(text[:k])
    assert X.read_vtk_polydata(tmp_path / "noblock.vtk", require_fields=("p", "U")).status == X.UNAVAILABLE
    (tmp_path / "nonl.vtk").write_bytes(text[:-1])
    assert X.read_vtk_polydata(tmp_path / "nonl.vtk").status == X.UNAVAILABLE
    assert X.read_vtk_polydata(tmp_path / "wall_False.vtk", require_fields=("p", "U", "rho", "T")).ok
    assert X.read_vtk_polydata(tmp_path / "missing.vtk").status == X.UNAVAILABLE


def test_raw_set_round_trip(tmp_path):
    rows = np.c_[np.linspace(0, 1, 7), np.linspace(1e5, 2e5, 7), np.linspace(300, 400, 7), np.ones(7), np.zeros(7),
                 np.zeros(7)]
    cols = ["distance", "p", "T", "U_x", "U_y", "U_z"]
    path = X.write_raw_set(tmp_path / "postProcessing" / "axisLine" / "0.5" / "line.xy", cols, rows,
                           segments=[0, 0, 0, 1, 1, 1, 1])
    s = X.read_raw_set(path)
    assert s.ok and s.columns == cols and np.allclose(s.data["p"], rows[:, 1], rtol=1e-14)
    assert [len(g) for g in s.segments] == [3, 4]
    assert X.postprocessing_files(tmp_path, "axisLine", "line.xy") == [path]
    assert X.read_raw_set(tmp_path / "nope.xy").status == X.UNAVAILABLE
    bad = tmp_path / "bad.xy"
    bad.write_text("# a b\n1 2\n3\n")
    assert X.read_raw_set(bad).status == X.UNAVAILABLE


def test_dat_history_round_trip_and_restart(tmp_path):
    d = tmp_path / "postProcessing" / "outletMassFlow"
    t1 = np.linspace(0.0, 1.0, 11)
    t2 = np.linspace(0.5, 2.0, 16)
    p1 = X.write_dat_history(d / "0" / "surfaceFieldValue.dat", selection="patch(outlet)", n_faces=32, area=1.5e-3,
                             columns=["sum(phi)"], times=t1, values=[[2.0 + t] for t in t1])
    p2 = X.write_dat_history(d / "0.5" / "surfaceFieldValue.dat", selection="patch(outlet)", n_faces=32,
                             area=1.5e-3, columns=["sum(phi)"], times=t2, values=[[3.0 + t] for t in t2])
    files = X.postprocessing_files(tmp_path, "outletMassFlow", "surfaceFieldValue.dat")
    assert files == [p1, p2]
    h = X.read_dat_history(files)
    assert h.ok and h.header["Selection"] == "patch(outlet)" and h.header["Faces"] == "32"
    assert h.columns == ["Time", "sum(phi)"]
    assert h.time_s[0] == 0.0 and h.time_s[-1] == 2.0 and len(h.time_s) == 5 + 16
    assert h.values["sum(phi)"][4] == pytest.approx(2.4) and h.values["sum(phi)"][5] == pytest.approx(3.5)
    pv = X.write_dat_history(tmp_path / "v.dat", selection="patch(wall)", n_faces=4, area=1.0,
                             columns=["areaNormalIntegrate(pEx)"], times=[0.1, 0.2],
                             values=[[np.array([1.0, 2.0, 3.0])], [np.array([4.0, 5.0, 6.0])]])
    hv = X.read_dat_history(pv)
    assert hv.ok and hv.values["areaNormalIntegrate(pEx)"].shape == (2, 3)
    assert X.read_dat_history(tmp_path / "none.dat").status == X.UNAVAILABLE
    part = tmp_path / "partial.dat"
    part.write_text(p1.read_text() + "   1.1\t3.0")
    hp = X.read_dat_history(part)
    assert hp.ok and hp.time_s[-1] == 1.0 and hp.files[0]["dropped_partial_last_row"]


def _two_cell_mesh():
    P = np.array([[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)], dtype=float)
    idx = lambda x, y, z: z * 6 + y * 3 + x
    internal = [[idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)]]
    inlet = [[idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)]]
    outlet = [[idx(2, 0, 0), idx(2, 1, 0), idx(2, 1, 1), idx(2, 0, 1)]]
    sides = []
    for c in (0, 1):
        sides += [[idx(c, 0, 0), idx(c + 1, 0, 0), idx(c + 1, 0, 1), idx(c, 0, 1)],
                  [idx(c, 1, 0), idx(c, 1, 1), idx(c + 1, 1, 1), idx(c + 1, 1, 0)],
                  [idx(c, 0, 0), idx(c, 1, 0), idx(c + 1, 1, 0), idx(c + 1, 0, 0)],
                  [idx(c, 0, 1), idx(c + 1, 0, 1), idx(c + 1, 1, 1), idx(c, 1, 1)]]
    faces_ = internal + inlet + outlet + sides
    owner = [0, 0, 1] + [0] * 4 + [1] * 4
    boundary = [dict(name="inlet", type="patch", nFaces=1, startFace=1),
                dict(name="outlet", type="patch", nFaces=1, startFace=2),
                dict(name="sides", type="wall", nFaces=8, startFace=3, inGroups=True)]
    return P, faces_, owner, [1], boundary


def test_poly_mesh_round_trip(tmp_path):
    P, F, own, nei, bnd = _two_cell_mesh()
    d = X.write_poly_mesh(tmp_path / "constant" / "polyMesh", points=P, faces=F, owner=own, neighbour=nei,
                          boundary=bnd, n_cells=2)
    m = X.read_poly_mesh(d)
    assert m.ok and m.n_cells == 2 and len(m.faces) == 11 and m.points_m.shape == (12, 3)
    assert [b["name"] for b in m.boundary] == ["inlet", "outlet", "sides"]
    assert "wall" in m.patch("sides")["inGroups"] and m.patch("sides")["type"] == "wall"
    assert m.internal_edges().tolist() == [[0, 1]]
    Sf = X.polygon_area_vectors(m.points_m, [m.faces[i] for i in m.patch_face_indices("outlet")])
    assert Sf.tolist() == [[1.0, 0.0, 0.0]]
    Sf_in = X.polygon_area_vectors(m.points_m, [m.faces[i] for i in m.patch_face_indices("inlet")])
    assert Sf_in.tolist() == [[-1.0, 0.0, 0.0]]
    (d / "neighbour").unlink()
    assert X.read_poly_mesh(d).status == X.UNAVAILABLE


def test_vol_field_forms_and_cell_data(tmp_path):
    n = 14
    C = np.c_[np.linspace(0, 1, n), np.full(n, 0.2), np.zeros(n)]
    t = tmp_path / "0.5"
    X.write_foam_field(t / "C", name="C", cls="volVectorField", internal=C, dimensions="[0 1 0 0 0 0 0]")
    X.write_foam_field(t / "U", name="U", cls="volVectorField", internal=np.tile([500.0, 0.0, 0.0], (n, 1)) +
                       np.c_[np.arange(n), np.zeros(n), np.zeros(n)],
                       boundary={"inlet": {"type": "fixedValue", "value": "nonuniform List<vector> 2((1 0 0) (2 0 0))"},
                                 "wall": {"type": "slip"}})
    X.write_foam_field(t / "p", name="p", cls="volScalarField", internal=np.linspace(1e5, 2e5, n))
    X.write_foam_field(t / "gradp", name="gradp", cls="volVectorField", internal=np.array([1e5, 0.0, 0.0]))
    X.write_foam_field(t / "T", name="T", cls="volScalarField", internal=np.array(300.0))
    short = t / "short"
    X.write_foam_field(short, name="short", cls="volScalarField", internal=np.arange(5.0) + 1)
    vs = X.read_vol_field(short)
    assert vs.ok and vs.internal.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    vu = X.read_vol_field(t / "U")
    assert vu.ok and vu.internal.shape == (n, 3) and vu.boundary["wall"]["type"] == ["slip"]
    assert vu.internal[3, 0] == 503.0
    block = t / "block"
    block.write_text(X._foam_header("volScalarField", "block") + "dimensions [0 0 0 0 0 0 0];\n"
                     "internalField nonuniform List<scalar> 4{2.5};\nboundaryField\n{\n}\n")
    vb = X.read_vol_field(block)
    assert vb.ok and vb.internal.tolist() == [2.5] * 4
    cells = X.read_cell_data(t)
    assert isinstance(cells, X.CellData) and cells.n == n
    assert np.allclose(cells.T_k, 300.0) and np.allclose(cells.gradp_pa_per_m[:, 0], 1e5)
    (t / "T").unlink()
    missing = X.read_cell_data(t)
    assert missing.status == X.UNAVAILABLE and "Ma" in missing.reason
    bad = t / "bad"
    bad.write_text(X._foam_header("volScalarField", "bad") + "internalField nonuniform List<scalar> 20\n(\n1\n2\n")
    assert X.read_vol_field(bad).status == X.UNAVAILABLE
    binfile = t / "bin"
    binfile.write_text("FoamFile\n{\n format binary;\n class volScalarField;\n object bin;\n}\n")
    assert X.read_vol_field(binfile).status == X.UNAVAILABLE
    assert X.read_vol_field(t / "nothing").status == X.UNAVAILABLE


def test_wall_face_table_reader(tmp_path):
    x = np.linspace(0.0, 1.0, 6)
    r = 1.0 + 0.1 * x
    C, Sf = faces(X.wedge_sector_faces(x, r, H), "wall", "wall")
    p = tmp_path / "raosim_wall_faces.npz"
    np.savez(p, x_a_m=x[:-1], r_a_m=r[:-1], x_b_m=x[1:], r_b_m=r[1:], Sf_m2=Sf, centre_m=C)
    t = X.read_wall_face_table(p)
    assert t["status"] == X.AVAILABLE and t["Sf_m2"].shape == (5, 3) and len(t["sha256"]) == 64
    np.savez(tmp_path / "bad.npz", x_a_m=x)
    assert X.read_wall_face_table(tmp_path / "bad.npz")["status"] == X.UNAVAILABLE
    assert X.read_wall_face_table(tmp_path / "none.npz")["status"] == X.UNAVAILABLE


def test_source_evidence_and_unverified_list():
    files = {e["file"] for e in X.SOURCE_EVIDENCE}
    assert "src/sampling/sampledSurface/writers/vtk/vtkSurfaceWriter.C" in files
    assert all(e["status"].startswith(("V13_SOURCE", "V13_ETC_TEMPLATE")) for e in X.SOURCE_EVIDENCE)
    assert X.UNVERIFIED_FOR_CFD0 and X.OF_COMMIT == "65eda17ad4caa916bfd0606039db92509670f9f7"


# --------------------------------------------------------------------------- writer template v2 monitors (opus_c_fix)
def _write_monitors(case, t, p0=1e6, astar=0.01, drift=0.0):
    n = len(t)
    jin_x = -2.0e4 * np.ones(n)
    pin = 1.0e5 * np.ones(n)
    jout_x = 1.0e4 * np.ones(n)
    pout = 2.0e3 * np.ones(n)
    # J_in,o + J_out,o + W_x = 0
    wx = -((jin_x - pin) + (jout_x + pout)) + drift * np.arange(n)
    pp = case / "postProcessing"
    for name, col, vals, vec in (("inletJ", "sum(U)", jin_x, True), ("outletJ", "sum(U)", jout_x, True),
                                 ("inletP", "areaIntegrate(p)", pin, False), ("outletP", "areaIntegrate(p)", pout, False),
                                 ("wallFxProbe", "areaNormalIntegrate(pEx)", wx, False),
                                 ("inletMassFlow", "sum(phi)", -30.0 * np.ones(n), False),
                                 ("outletMassFlow", "sum(phi)", 30.0 * np.ones(n), False)):
        rows = [[(v, 1.0, 0.0)] if vec else [v] for v in vals]
        X.write_dat_history(pp / name / "0" / "surfaceFieldValue.dat", selection=f"patch({name})", n_faces=4, area=1.0,
                            columns=[col], times=list(t), values=rows)
    return (-(jin_x - pin) - wx) / (p0 * astar)


def test_v2_cf_series_from_monitors(tmp_path):
    t = np.linspace(1e-6, 1e-4, 50)
    expect = _write_monitors(tmp_path, t)
    hist = X.read_monitor_histories(tmp_path, names=X.PER_STEP_MONITORS)
    assert all(h.ok for h in hist.values()), {k: h.reason for k, h in hist.items()}
    cf = X.cf_series(hist, p0_pa=1e6, A_star_wedge_m2=0.01)
    assert cf["status"] == X.AVAILABLE and cf["n_dropped_unaligned"] == 0
    assert np.allclose(cf["cf_wall"], expect, rtol=1e-14) and np.allclose(cf["cf_wall"], cf["cf_out"], rtol=1e-12)
    assert np.allclose(cf["mass_imbalance"], 0.0)
    del hist["wallFxProbe"]
    assert X.cf_series(hist, p0_pa=1e6, A_star_wedge_m2=0.01)["status"] == X.UNAVAILABLE


def test_v2_entropy_diagnostic_and_ignored_fields(tmp_path):
    g, R = 1.23, 287.0
    gas = X.GasModel.constant_gamma(g, R)
    T = np.array([3000.0, 2500.0, 2000.0])
    p = 1e6 * (T / 3000.0) ** (g / (g - 1))
    assert np.allclose(X.entropy_excess(p, T, gas, p0_pa=1e6, T0_k=3000.0), 0.0, atol=1e-12)
    for tdir, pf in (("0.001", p), ("0.002", p * np.array([1.0, 1.05, 1.0]))):
        X.write_foam_field(tmp_path / tdir / "p", name="p", cls="volScalarField", internal=pf)
        X.write_foam_field(tmp_path / tdir / "T", name="T", cls="volScalarField", internal=T)
    d = X.entropy_diagnostic(tmp_path, gas, p0_pa=1e6, T0_k=3000.0)
    assert d["threshold_label"] == "POLICY" and d["threshold"] == 0.02
    assert d["per_write"][0]["s_prime_max"] == pytest.approx(0.0, abs=1e-12)
    assert d["s_prime_max"] == pytest.approx(math.log(1.05)) and not d["passed"]
    for nm in ("ex", "pEx", "Ux", "Uy", "Uz", "magSqr(Uz)"):
        assert X.is_monitor_bookkeeping_field(nm)
    assert not X.is_monitor_bookkeeping_field("U") and "U_z" in X.NON_DIAGNOSTIC["exitPlaneLine"]
