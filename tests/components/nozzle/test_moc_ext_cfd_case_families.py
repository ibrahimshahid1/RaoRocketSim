"""Static checks of the rev2 CFD case families (tests/experiments/nozzle/moc_ext_cfd_case_families.py).

Write-only research code, opt-in; never runs OpenFOAM or any other process (subprocess is monkeypatched).  Uses a
synthetic Nozzle-B-like contour, a synthetic inflow-plane file and a manufactured NASA-7 set.
"""

import io
import json
import math
import os
import subprocess

import numpy as np
import pytest

from tests.experiments.nozzle import moc_ext_cfd_case_families as fam

E13 = fam.E13
BASE = dict(turn_limit_deg=0.5, coarse_dx_rt=0.05, coarse_nr=8)


def _synthetic_src():
    Rt, Rd, tb = 1.0, 0.382, math.radians(20.0)
    ph = np.linspace(0.0, tb, 400)
    arc = np.c_[Rd * np.sin(ph), Rt + Rd * (1.0 - np.cos(ph))]
    xB, rB = arc[-1]
    xE, rE = 2.0, 1.6
    t = np.linspace(0.0, 1.0, 30)[1:]
    dx = xE - xB
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    r = h00 * rB + h10 * dx * math.tan(tb) + h01 * rE + h11 * dx * math.tan(math.radians(8.0))
    wall = np.vstack([arc, np.c_[xB + t * dx, r]])
    cfg = dict(Rt=1.0, epsilon=rE**2, gamma=1.23, starting_line_method="kliegel_levine")
    return dict(wall_raw=wall, theta_B=tb, B=(xB, rB), E=(xE, rE), E_state=dict(M=2.5, theta_rad=0.14),
                B_state=dict(M=1.9, theta_rad=tb), D=(1.0, 1.0), thrust_coefficient=1.5, Rt=Rt, Rd=Rd, Ru=1.5,
                gamma=1.23, epsilon=rE**2, config=cfg, kind="synthetic", files={})


def _plane(tmp, src, p, profile, name):
    xs, rw, tw = fam.choose_x_s(src, p)
    path = os.path.join(tmp, name)
    with open(path, "w") as f:
        json.dump(fam.synthetic_inflow_plane("nozzleB", xs, rw, tw, src["gamma"], profile=profile), f)
    return fam.load_inflow_plane(path, allow_synthetic=True, case="nozzleB")


def _ctx(tmp, src, p, plane, nasa7, **kw):
    return dict(dict(nozzleB_src=src, p=p, base=BASE, nozzleB_plane=plane, top_plane=None, nasa7=nasa7,
                     include_l4_matched=False, kl_sensitivities=True, inputs=str(tmp), ds=1e-4,
                     top_plane_search_dir=str(tmp)), **kw)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("families")

    def _no_process(*a, **k):
        raise AssertionError("case writer spawned a process")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "Popen", _no_process)
        src = _synthetic_src()
        p = dict(E13.DEFAULTS, gamma=src["gamma"])
        plane = _plane(str(tmp), src, p, "nonuniform", "plane_nonuniform.json")
        n7path = os.path.join(str(tmp), "nasa7.json")
        fam.write_nasa7(n7path, fam.manufactured_nasa7_set())
        nasa7 = fam.load_nasa7(n7path)
        plans, unavailable = fam.family_plans(_ctx(tmp, src, p, plane, nasa7))
        walls = {}
        built = {pl["case_id"]: (pl, fam.build_case(pl, walls)) for pl in plans}
        yield dict(tmp=tmp, src=src, p=p, plane=plane, nasa7=nasa7, plans=plans, unavailable=unavailable,
                   walls=walls, built=built)


def test_families_present_and_static_checks(world):
    fams = {pl["family"] for pl in world["plans"]}
    assert fams == {"nozzleB_fullconv", "nozzleB_matched", "top_fullconv", "janaf_fullconv", "kl_throat"}
    assert [u["family"] for u in world["unavailable"]] == ["top_matched"]
    for cid, (pl, (files, man, mesh)) in world["built"].items():
        assert man["static_checks"]["all_pass"], (cid, man["static_checks"])
        assert man["geometry"]["faceting"]["polyline_turn_ok"] and man["geometry"]["faceting"]["segment_ratio_ok"]
        assert man["schema"] == E13.MANIFEST_SCHEMA and man["case_id"] == cid and man["family"] == pl["family"]
        assert man["runtime_compatibility"].startswith("PENDING") and man["solver_executed"] is False


def test_no_forbidden_function_object_in_any_mu_zero_case(world):
    for cid, (pl, (files, man, mesh)) in world["built"].items():
        assert E13.transport_mu_zero(files) is True, cid
        assert E13.forbidden_function_objects(files) == [], cid
        assert man["static_checks"]["no_forbidden_function_objects_when_mu_zero"]
    files = dict(next(iter(world["built"].values()))[1][0])
    files["system/functions"] += "\n#includeFunc forcesCompressible(name=wallForces, patches=(wall))\n"
    assert E13.forbidden_function_objects(files) == ["system/functions: forcesCompressible"]


def test_wall_faces_closure_and_normals_every_family(world):
    seen = set()
    for cid, (pl, (files, man, mesh)) in world["built"].items():
        seen.add(pl["family"])
        wt = np.load(io.BytesIO(mesh["wall_faces_npz"]), allow_pickle=False)
        X, R, half = mesh["X"], mesh["R"], mesh["half"]
        expected = (R[0] ** 2 - R[-1] ** 2) * math.sin(2 * half) / 2
        assert abs(wt["Sf_m2"][:, 0].sum() - expected) <= 1e-12 * abs(expected), cid
        assert np.all(wt["Sf_m2"][:, 1] > 0), cid
        c = man["geometry"]["closed_surface_check"]
        assert c["closed_surface_rel"] <= 1e-12 and c["wall_min_n_r"] > 0, cid
        assert c["inlet_normals_negative_x"] and c["outlet_normals_positive_x"]
    assert seen == {"nozzleB_fullconv", "nozzleB_matched", "top_fullconv", "janaf_fullconv", "kl_throat"}


def _list_len(text):
    parsed = E13.parse_foam(text)["boundaryField"]["inlet"]["value"]
    return int(parsed[2]), len(parsed[3])


def test_inlet_lists_and_mass_defect_convergence(world, tmp_path):
    matched = {pl["lv"]["case_suffix"]: (pl, b) for cid, (pl, b) in world["built"].items()
               if pl["family"] == "nozzleB_matched"}
    assert set(matched) == {"L1", "L2", "L3", "FP_L2", "FP_L3", "L3_wedge0p2"}
    for suffix, (pl, (files, man, mesh)) in matched.items():
        n = pl["lv"]["nr"]
        assert man["inflow"]["n_inlet_faces"] == n == mesh["nr"]
        for fld in ("0/p", "0/T", "0/U"):
            assert _list_len(files[fld]) == (n, n), (suffix, fld)
        assert man["static_checks"]["nonuniform_list_lengths_ok"]
        assert man["inflow"]["mode"] == "supersonic_plane" and man["inflow"]["synthetic"] is True
        assert man["inflow"]["cfd1a_eligible"] is False
    d = [matched[k][1][1]["inflow"]["mass_flux"]["defect"] for k in ("L1", "L2", "L3")]
    assert abs(d[0] / d[1]) >= 2 ** 1.5 and abs(d[1] / d[2]) >= 2 ** 1.5, d
    assert abs(d[2]) <= 1e-3
    uni = _plane(str(tmp_path), world["src"], world["p"], "uniform", "plane_uniform.json")
    plans, _ = fam.family_plans(_ctx(tmp_path, world["src"], world["p"], uni, None, kl_sensitivities=False),
                                families=("nozzleB_matched",))
    for pl in plans:
        if pl["lv"]["case_suffix"] in ("L1", "L2", "L3"):
            man = fam.build_case(pl, {})[1]
            assert abs(man["inflow"]["mass_flux"]["defect"]) <= 1e-12, pl["case_id"]


def test_janaf_dictionary_and_cp(world):
    (pl, (files, man, mesh)), = [v for v in world["built"].values() if v[0]["family"] == "janaf_fullconv"]
    d = E13.parse_foam(files["constant/physicalProperties"])
    tt = d["thermoType"]
    assert set(tt) == set(E13.THERMO_TYPE_KEYS)
    assert [tt[k][0] for k in E13.THERMO_TYPE_KEYS] == ["hePsiThermo", "pureMixture", "const", "janaf", "perfectGas",
                                                        "specie", "sensibleInternalEnergy"]
    th = d["mixture"]["thermodynamics"]
    lo = [float(v) for v in th["lowCpCoeffs"][0]]
    hi = [float(v) for v in th["highCpCoeffs"][0]]
    Tl, Tc, Th = float(th["Tlow"][0]), float(th["Tcommon"][0]), float(th["Thigh"][0])
    assert len(lo) == 7 and len(hi) == 7 and Tl < Tc <= Th
    assert d["mixture"]["transport"]["mu"] == ["0"]
    n7 = world["nasa7"]
    writer = E13.Nasa7(dict(Tlow=Tl, Tcommon=Tc, Thigh=Th, low=lo, high=hi))
    Ts = np.array([250.0, 700.0, 1000.0, 2200.0, 3600.0])
    ref = np.array([np.polyval((n7["low"] if T < n7["Tcommon"] else n7["high"])[4::-1], T) for T in Ts])
    assert np.max(np.abs(writer.cp_R(Ts) / ref - 1.0)) <= 1e-12
    g = man["gas"]
    assert g["model"] == "nasa7_frozen" and g["nasa7"]["sha256"] == n7["sha256"]
    assert g["nasa7"]["coverage"]["covers_flow"] is True
    assert man["inflow"]["bc_gamma"] == pytest.approx(float(writer.gamma(np.array([E13.DEFAULTS["T0_k"]]))[0]), rel=1e-15)
    assert "gamma(T0)" in man["inflow"]["bc_gamma_policy"]
    assert pl["case_id"] == "janaf_fullconv_manufactured_L1"


def test_janaf_unavailable_without_input(world, tmp_path):
    plans, un = fam.family_plans(_ctx(tmp_path, world["src"], world["p"], world["plane"], None),
                                 families=("janaf_fullconv",))
    assert plans == [] and un[0]["status"] == "UNAVAILABLE" and un[0]["input_slot"]["cli"] == "--nasa7-json PATH"
    assert any("catalog_v1.json" in e for e in un[0]["evidence"])


def test_top_matched_with_pass_file(world, tmp_path):
    x, r, labels, th, meta = fam.top_contour_arrays()
    con = fam.contour_from_arrays(x, r, labels, th)
    xs = 0.5
    sec = next(s for s in con["sections"] if s[2] <= xs < s[3])
    rw = float(sec[1](np.array([xs]))[1][0])
    tw = math.atan(float(sec[6](np.array([xs]))[0]))
    d = fam.synthetic_inflow_plane("top", xs, rw, tw, 1.2)
    d.update(synthetic=False, source=dict(kind="test"))
    with open(tmp_path / "moc_inflow_plane_top_L1.json", "w") as f:
        json.dump(d, f)
    found = fam.find_plane_file("top", str(tmp_path))
    assert found is not None and found["case"] == "top"
    plans, un = fam.family_plans(_ctx(tmp_path, world["src"], world["p"], world["plane"], None, top_plane=found,
                                      base=dict(BASE, turn_limit_deg=1.0, coarse_dx_rt=0.1)), families=("top_matched",))
    assert un == [] and [pl["lv"]["level"] for pl in plans] == ["L1", "L2", "L3"]
    files, man, mesh = fam.build_case(plans[0], {})
    assert man["static_checks"]["all_pass"] and abs(man["inflow"]["mass_flux"]["defect"]) < 1e-2
    assert man["geometry"]["x_inlet_m"] == pytest.approx(xs)


def test_level_sequences_and_wedge_only_at_l3(world):
    gc = fam.geometry_consistent_levels(BASE, include_l4=True)
    assert [lv["level"] for lv in gc] == ["L1", "L2", "L3", "L4"]
    for a, b in zip(gc[:-1], gc[1:]):
        assert b["turn_limit_deg"] == a["turn_limit_deg"] / 2 and b["coarse_dx_rt"] == a["coarse_dx_rt"] / 2
        assert b["nr"] == 2 * a["nr"] and b["axial_cells_per_block"] == 1
    fp = fam.fixed_polyline_levels(BASE)
    assert all(lv["turn_limit_deg"] == BASE["turn_limit_deg"] and not lv["geometry_consistent"] for lv in fp)
    wedge = [pl for pl in world["plans"] if pl["lv"]["wedge_total_deg"] != E13.DEFAULTS["wedge_total_deg"]]
    assert wedge and all(pl["lv"]["level"] == "L3" and pl["lv"]["wedge_total_deg"] == 0.2 for pl in wedge)
    l1 = world["built"]["nozzleB_matched_L1"][1][2]
    fp3 = world["built"]["nozzleB_matched_FP_L3"][1][2]
    assert np.array_equal(l1["X"], fp3["X"]) and fp3["nr"] == 4 * l1["nr"]
    l3 = world["built"]["nozzleB_matched_L3"][1][2]
    assert len(l3["X"]) > len(l1["X"])


def test_manifests_stationarity_and_flow_through(world):
    for cid, (pl, (files, man, mesh)) in world["built"].items():
        rc = man["run_controls"]
        assert rc["stationarity"]["mass_imbalance_max"] == 1e-4 and rc["stationarity"]["cf_drift_max"] == 1e-5, cid
        assert rc["flow_through_integral_s"] > 0 and rc["end_time_s"] > rc["flow_through_integral_s"]
        for k in ("geometry", "gas", "inflow", "start_line_identity", "normalization", "refinement"):
            assert man[k], (cid, k)
        assert man["geometry"]["contour_source"]
        assert man["refinement"]["geometry_consistent"] == pl["lv"]["geometry_consistent"]


def test_contour_builder_csv_arrays_and_hash(world, tmp_path):
    x, r, labels, th = fam.kl_contour_arrays(1.5)
    a = fam.contour_from_arrays(x, r, labels, th)
    path = tmp_path / "kl.csv"
    sha = fam.write_contour_csv(str(path), x, r, labels, th)
    c = fam.contour_from_csv(str(path))
    assert c["sha256"] == a["sha256"] and c["source"]["sha256"] == sha and c["throat_section"] == 2
    p = dict(world["p"], turn_limit_deg=0.5, coarse_dx_rt=0.05, gamma=1.23)
    Xa, Ra, _, _ = fam.build_wall_generic(a, p, ds=1e-4)
    Xc, Rc, _, ga = fam.build_wall_generic(c, p, ds=1e-4)
    assert np.array_equal(Xa, Xc) and np.array_equal(Ra, Rc) and ga["throat_is_station"]
    r2 = np.array(r)
    r2[10] *= 1.0 + 1e-9
    assert fam.contour_from_arrays(x, r2, labels, th)["sha256"] != a["sha256"]
    with pytest.raises(ValueError):
        fam.contour_from_arrays(x, r, labels, th - 5)


def test_inflow_plane_loader_rejects(world, tmp_path):
    good = json.load(open(os.path.join(fam.ROOT, world["plane"]["path"])))
    for change, needle in ((dict(status="FAIL"), "status"), (dict(selected_for_cfd1a=False), "selected"),
                           (dict(schema="x"), "schema")):
        bad = dict(good, **change)
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=needle):
            fam.load_inflow_plane(str(path), allow_synthetic=True)
    path = tmp_path / "syn.json"
    path.write_text(json.dumps(good))
    with pytest.raises(ValueError, match="synthetic"):
        fam.load_inflow_plane(str(path))


def _d6_dir(tmp, world, per, l_star, status):
    d6 = tmp / "d6"
    d6.mkdir(parents=True, exist_ok=True)
    xs, rw, tw = fam.choose_x_s(world["src"], world["p"])
    base = fam.synthetic_inflow_plane("nozzleB", xs, rw, tw, world["src"]["gamma"])
    base.update(synthetic=False, source=dict(kind="test", start_line_variant="V0"))
    rec = {}
    for tag, n, dt in fam.D6_LEVELS:
        d = dict(base, level=dict(n_start=n, dtheta_kernel_deg=dt), selected_for_cfd1a=(n, dt) == l_star,
                 status=per[tag])
        p = d6 / f"moc_inflow_plane_nozzleB_{tag}.json"
        p.write_text(json.dumps(d))
        rec[f"nozzleB_{tag}"] = {fam._rel(str(p)): E13.sha256_file(str(p))}
    res = dict(status=status, status_by_case=dict(nozzleB=status, top="FAIL"),
               L_star=dict(n_start=l_star[0], dtheta_kernel_deg=l_star[1]), hypotheses=dict(D6=dict(nozzleB=per)),
               plane_files_sha256=rec)
    (d6 / "result.json").write_text(json.dumps(res))
    return d6


def test_resolve_nozzleB_plane_follows_d6(world, tmp_path):
    src, p = world["src"], world["p"]
    d6 = _d6_dir(tmp_path, world, dict(n128_dt0p03125="PASS", n64_dt0p0625="PASS"), (128, 0.03125), "PASS")
    plane, info = fam.resolve_nozzleB_plane("auto", src, p, d6_dir=str(d6), inputs=str(tmp_path / "in"))
    assert not plane.get("synthetic") and plane["level"] == dict(n_start=128, dtheta_kernel_deg=0.03125)
    assert info["status"] == "AVAILABLE" and info["d6_status"] == "PASS" and info["sha256_matches_d6_record"]
    pl = fam.family_plans(_ctx(tmp_path, src, p, plane, None), families=("nozzleB_matched",))[0][0]
    man = fam.build_case(pl, {})[1]
    assert man["inflow"]["cfd1a_eligible"] and man["inflow"]["plane_level"]["n_start"] == 128
    d6 = _d6_dir(tmp_path / "b", world, dict(n128_dt0p03125="FAIL", n64_dt0p0625="PASS"), (64, 0.0625), "PASS")
    plane, info = fam.resolve_nozzleB_plane("auto", src, p, d6_dir=str(d6), inputs=str(tmp_path / "in"))
    assert plane["level"]["n_start"] == 64 and info["status"] == "AVAILABLE"
    d6 = _d6_dir(tmp_path / "b", world, dict(n128_dt0p03125="FAIL", n64_dt0p0625="PASS"), (128, 0.03125), "PASS")
    with pytest.raises(ValueError, match="inconsistent"):
        fam.resolve_nozzleB_plane("auto", src, p, d6_dir=str(d6), inputs=str(tmp_path / "in"))
    d6 = _d6_dir(tmp_path / "c", world, dict(n128_dt0p03125="FAIL", n64_dt0p0625="FAIL"), (128, 0.03125), "FAIL")
    plane, info = fam.resolve_nozzleB_plane("auto", src, p, d6_dir=str(d6), inputs=str(tmp_path / "in"))
    assert plane["synthetic"] and not plane.get("npz_sha256")
    assert info["status"] == "UNAVAILABLE" and info["d6_status"] == "FAIL" and "FAIL" in info["reason"]
    plane, info = fam.resolve_nozzleB_plane("auto", src, p, d6_dir=str(tmp_path / "none"), inputs=str(tmp_path / "in"))
    assert plane["synthetic"] and info["d6_status"] == "ABSENT"
    d6 = _d6_dir(tmp_path, world, dict(n128_dt0p03125="PASS", n64_dt0p0625="PASS"), (128, 0.03125), "PASS")
    f = d6 / "moc_inflow_plane_nozzleB_n128_dt0p03125.json"
    f.write_text(f.read_text().replace('"gamma": 1.23', '"gamma": 1.2300000001'))
    with pytest.raises(ValueError, match="sha256 differs"):
        fam.resolve_nozzleB_plane("auto", src, p, d6_dir=str(d6), inputs=str(tmp_path / "in"))


def test_determinism_two_builds(world):
    for cid in ("nozzleB_matched_L1", "top_fullconv_L1", "janaf_fullconv_manufactured_L1", "kl_throat_R0p625_g1p4_L1"):
        pl, (files, man, mesh) = world["built"][cid]
        files2, man2, mesh2 = fam.build_case(pl, {})
        assert files == files2 and mesh["wall_faces_npz"] == mesh2["wall_faces_npz"], cid


# --------------------------------------------------------------------------- writer template v2 (opus_c_fix)
def _bf(files, fld):
    txt, _ = E13.strip_internal_list(files[fld])
    return E13.parse_foam(txt)["boundaryField"]


def test_v2_inlet_u_bc_per_family(world):
    seen = set()
    for cid, (pl, (files, man, mesh)) in world["built"].items():
        inlet = _bf(files, "0/U")["inlet"]
        if man["inflow"]["mode"] == "total_conditions":
            assert inlet["type"] == ["directionMixed"], cid
            assert inlet["valueFraction"] == ["uniform", ["0", "0", "0", "0", "0", "1"]], cid
            assert inlet["refValue"] == ["uniform", ["0", "0", "0"]], cid
            seen.add("dm")
        else:
            assert inlet["type"] == ["fixedValue"], cid
            assert pl["family"] in ("nozzleB_matched", "top_matched")
            seen.add("fv")
        assert man["static_checks"]["bc_required_entries_present"], cid
    assert seen == {"dm", "fv"}


def test_v2_every_case_maxco_q1d_ic_monitors(world):
    for cid, (pl, (files, man, mesh)) in world["built"].items():
        assert "maxCo           0.2;" in files["system/controlDict"], cid
        assert "nOuterCorrectors" not in files["system/fvSolution"]
        assert not any(k.endswith("fvConstraints") for k in files)
        st = man["static_checks"]
        assert st["internal_field_lists_ok"] and st["volFieldValue_cellZone_all"] and st["function_templates_known"]
        assert set(st["internal_field_lists"]) == {"0/p", "0/T", "0/U"}
        ic = man["initial_conditions"]
        assert ic["kind"] == "q1d_isentropic" and ic["T_max_k"] <= world["p"]["T0_k"] * (1 + 1e-12), cid
        assert set(E13.MONITOR_NAMES) <= set(st["function_object_names"]), cid
        assert man["numerics_decisions"]["maxCo"] == 0.2 and man["template"]["version"] == 2


def test_v2_per_family_maxco_override(world):
    pl = dict(next(p for p, _ in world["built"].values() if p["family"] == "top_fullconv"), max_co=0.15)
    files, man, mesh = fam.build_case(pl, {})
    assert "maxCo           0.15;" in files["system/controlDict"] and man["mesh_and_numerics"]["maxCo"] == 0.15


def test_v2_guard_out_protects_originals():
    with pytest.raises(SystemExit):
        fam.guard_out(os.path.join(fam.PKG, "cases"), fam.OUT_DEFAULT)
    with pytest.raises(SystemExit):
        fam.guard_out(os.path.join(fam.PKG, "cfd0_dry_run"), fam.OUT_DEFAULT)
    with pytest.raises(SystemExit):
        fam.guard_out("/tmp/elsewhere", fam.OUT_DEFAULT)
    with pytest.raises(SystemExit):
        fam.guard_out(os.path.join(E13.PLAN, "rev2"), fam.OUT_DEFAULT)
    fam.guard_out(os.path.join(E13.PLAN, "rev2", "opus_c_fix", "cases"), fam.OUT_DEFAULT)
    ids = [d["id"] for d in fam.DECISIONS_PENDING_OWNER]
    assert ids[:2] == ["D-stat-1", "D-stat-2"] and all("PENDING" in d["status"] for d in fam.DECISIONS_PENDING_OWNER)


FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.mark.parametrize("cid", ["nozzleB_fullconv_L1", "nozzleB_matched_FP_L2"])
def test_v2_q1d_cell_order_matches_blockmesh_fixture(world, cid):
    """The Q1D initial fields are written in blockMesh cell order.  Fixture: blockMesh + foamPostProcess -func
    writeCellCentres on the same test-sized case (FP_L2 has axial_cells_per_block 2, the silent-failure case)."""
    path = os.path.join(FIXTURES, f"cellcentres_{cid}.npz")
    if not os.path.exists(path):
        pytest.skip(f"fixture {path} absent")
    pl, (files, man, mesh) = world["built"][cid]
    with np.load(path) as z:
        Cx, Cy, sha = np.asarray(z["Cx"]), np.asarray(z["Cy"]), str(z["blockMeshDict_sha256"])
    # No sha gate (review MINOR-2): the Mac and the XPS render blockMeshDicts that differ in the last digit, and a
    # skip would silently drop the only full-mesh order guard there.  The nearest-index check below is robust to
    # round-off (it needs |dC| < 0.1 dx_min); a real mesh change fails with the cell-count or index assertion.
    sha_matches = E13.sha256_bytes(files["system/blockMeshDict"].encode()) == sha
    C = E13.cell_centres(mesh["V"], mesh["Bk"], mesh["nx"], mesh["nr"])
    assert C.shape[0] == len(Cx) == man["static_checks"]["n_cells"], \
        f"mesh changed since the fixture was generated (blockMeshDict sha match: {sha_matches}); regenerate it"
    from scipy.spatial import cKDTree
    d, idx = cKDTree(np.c_[Cx, Cy]).query(C[:, :2])
    assert np.array_equal(idx, np.arange(len(Cx)))
    dx_min = man["static_checks"]["axial_cell_size_min_max_m"][0]
    assert d.max() <= 0.1 * dx_min, d.max()
    if cid.endswith("FP_L2"):
        assert int(np.max(mesh["nx"])) == 2


# --------------------------------------------------------------------------- fix-up pass (review MAJOR-2)
def test_fixup_guard_out_refuses_subdirectories_of_originals():
    rev2 = os.path.join(E13.PLAN, "rev2")
    for bad in (os.path.join(fam.PKG, "cases", "nozzleB_fullconv"),
                os.path.join(fam.PKG, "cfd0_dry_run", "nozzleB_fullconv_L1"),
                os.path.join(fam.PKG, "inputs"), os.path.join(fam.PKG, "e13", "x"),
                os.path.join(fam.PKG, "cases", "..", "cases", "sub"), fam.PKG, rev2, E13.PLAN):
        with pytest.raises(SystemExit):
            fam.guard_out(bad, fam.OUT_DEFAULT)
        with pytest.raises(SystemExit):  # --overwrite-default never opens a sub-directory or another set
            if os.path.realpath(bad) != os.path.realpath(fam.OUT_DEFAULT):
                fam.guard_out(bad, fam.OUT_DEFAULT, overwrite_default=True)
            else:
                raise SystemExit
    fam.guard_out(fam.OUT_DEFAULT, fam.OUT_DEFAULT, overwrite_default=True)  # in-place regeneration only
    fam.guard_out(os.path.join(rev2, "opus_c_fix", "cases"), fam.OUT_DEFAULT)


def test_fixup_guard_out_resolves_symlinks(tmp_path):
    rev2 = os.path.join(E13.PLAN, "rev2")
    link = tmp_path / "lnk"
    os.symlink(os.path.join(fam.PKG, "cases"), link)
    with pytest.raises(SystemExit):
        fam.guard_out(str(link / "nozzleB_fullconv"), fam.OUT_DEFAULT)
    with pytest.raises(SystemExit):
        fam.guard_out(str(tmp_path), fam.OUT_DEFAULT)
    assert fam._inside(os.path.join(rev2, "a", "..", "opus_b_B1", "cases", "x"), os.path.join(fam.PKG, "cases"))


def test_fixup_clear_out_refuses_foreign_directories(tmp_path):
    foreign = tmp_path / "research"
    foreign.mkdir()
    (foreign / "notes.md").write_text("keep")
    with pytest.raises(SystemExit):
        fam.clear_out(str(foreign))
    assert (foreign / "notes.md").read_text() == "keep"
    lnk = tmp_path / "lnk"
    os.symlink(foreign, lnk)
    with pytest.raises(SystemExit):
        fam.clear_out(str(lnk))
    new = tmp_path / "new"
    fam.clear_out(str(new))
    assert (new / fam.GENERATED_MARKER).exists()
    (new / "case.txt").write_text("x")
    fam.clear_out(str(new))  # created by this tool: cleared and re-marked
    assert sorted(os.listdir(new)) == [fam.GENERATED_MARKER]
    old = tmp_path / "old_set"
    old.mkdir()
    (old / "case_set_manifest.json").write_text("{}")
    fam.clear_out(str(old))
    empty = tmp_path / "empty"
    empty.mkdir()
    fam.clear_out(str(empty))


def test_fixup_resolve_inputs_dir():
    rev2 = os.path.join(E13.PLAN, "rev2")
    out = os.path.join(rev2, "opus_c_fix", "cases")
    assert fam.resolve_inputs_dir(out) == os.path.realpath(os.path.join(rev2, "opus_c_fix", "inputs"))
    for bad in (fam.INPUTS, os.path.join(fam.INPUTS, "sub"), os.path.join(fam.PKG, "cases", "inputs")):
        with pytest.raises(SystemExit):
            fam.resolve_inputs_dir(out, bad)
    with pytest.raises(SystemExit):  # default <out>/../inputs of an out inside the recorded package
        fam.resolve_inputs_dir(os.path.join(fam.PKG, "cases"))
    # --overwrite-default unlocks the recorded inputs only for an in-place regeneration of a recorded default set
    for default in (os.path.join(fam.PKG, "cases"), os.path.join(fam.PKG, "cfd0_dry_run")):
        assert fam.resolve_inputs_dir(default, overwrite_default=True) == os.path.realpath(fam.INPUTS)
        assert fam.resolve_inputs_dir(default, fam.INPUTS, overwrite_default=True) == os.path.realpath(fam.INPUTS)
    for other in (out, os.path.join(fam.PKG, "new_set"), os.path.join(rev2, "opus_b_B3", "cases")):
        with pytest.raises(SystemExit):
            fam.resolve_inputs_dir(other, fam.INPUTS, overwrite_default=True)
    with pytest.raises(SystemExit):  # out = opus_b_B1/new_set: default <out>/../inputs is the recorded inputs
        fam.resolve_inputs_dir(os.path.join(fam.PKG, "new_set"), overwrite_default=True)
    with pytest.raises(SystemExit):
        fam.resolve_inputs_dir(out, os.path.join(fam.PKG, "e13"), overwrite_default=True)


def test_fixup_library_inputs_required(world):
    with pytest.raises(ValueError):
        fam.resolve_nozzleB_plane("synthetic", world["src"], world["p"])
    ids = [d["id"] for d in fam.DECISIONS_PENDING_OWNER]
    assert {"D-swirl-ratio", "D-inlet-pitch", "D-production-gate"} <= set(ids)


def test_rao_family_is_opt_in():
    assert "rao_fullconv" in fam.OPTIONAL_FAMILIES
    assert "rao_fullconv" not in fam.FAMILIES


@pytest.mark.slow
def test_rao_contour_arrays_follow_the_solved_wall_and_top_convergent_side():
    # Rao/BVP bell at the TOP E10 conditions (IBR-41 follow-up): gates pass, the throat is a section junction, the
    # bell is C1 at B and matches every MOC wall node and slope, and the convergent side is the TOP one.
    x, r, labels, throat, meta = fam.rao_contour_arrays()
    tx, tr, tlabels, tthroat, _ = fam.top_contour_arrays()
    rt = fam.TOP_E10["Rt"]
    assert all(meta["gates"].values())
    assert r[throat] == pytest.approx(rt) and x[throat] == pytest.approx(0.0, abs=1e-15)
    n_conv = 2 + len([s for s in tlabels if s == "upstream_arc"])
    np.testing.assert_array_equal(x[:n_conv], tx[:n_conv])
    np.testing.assert_array_equal(r[:n_conv], tr[:n_conv])
    nodes = np.asarray(meta["wall_nodes_over_rt"])
    bell = np.array([lab == "bell" for lab in labels])
    xb, rb = np.asarray(x)[bell] / rt, np.asarray(r)[bell] / rt
    np.testing.assert_allclose(np.interp(nodes[:, 0], xb, rb), nodes[:, 1], atol=1e-9)
    slope = np.gradient(rb, xb)
    np.testing.assert_allclose(np.interp(nodes[1:-1, 0], xb, slope), np.tan(nodes[1:-1, 2]), atol=2e-3)
    assert meta["theta_b_deg"] == pytest.approx(math.degrees(nodes[0, 2]))
    assert nodes[-1, 0] * rt == pytest.approx(meta["Ln_m"])
    assert meta["Ln_m"] == pytest.approx(meta["top_Ln_m"], rel=1e-4)
    assert meta["node_chord_vs_mean_angle_max_deg"] < 0.1
    contour = fam.contour_from_arrays(x, r, labels, throat)
    assert contour["section_names"] == ["cone", "upstream_arc", "downstream_arc", "bell"]


def test_rao_e10_length_matches_the_top_bell():
    from lrekit.components.nozzle.geometry import bell_nozzle_contour
    from lrekit.components.nozzle.solvers.variational import _target_length

    top = bell_nozzle_contour(**fam.TOP_E10)
    L = _target_length(1.0, fam.RAO_E10["epsilon"], fam.RAO_E10["length_pct"])
    assert L * fam.TOP_E10["Rt"] == pytest.approx(top["Ln"], rel=1e-12)


def test_rao_eng13_family_is_opt_in_and_uses_the_reference_engine_point():
    """RAO_ENG13 matches the 13 kN reference engine argfile, except epsilon.

    Epsilon (decision D-02, accepted 2026-12-12): RAO_ENG13 is the CFD input
    recorded on 2026-12-11 (commit bb3ebe4) in tests/experiments, a frozen
    experiment record that the D-02 re-baseline does not edit.  Its epsilon
    4.524 is the argfile value before D-02: the sea-level matched expansion
    Pe = Pa for the argfile's Pc and pa/p0 at gamma 1.24
    (core.gas_dynamics.expansion_ratio_from_pressure gives 4.5235), rounded to
    the 3 decimals the argfile carried.  D-02 moved the argfile to epsilon
    5.0, the lowest knot of the held SP-125 Fig. 4-14 v2 chart, so the two now
    differ on purpose.  The epsilon check therefore compares RAO_ENG13 with
    the matched-expansion derivation instead of with the argfile.  4.524 is
    below the chart domain: the RAO_ENG13 solve takes its theta_N/theta_E
    chart diagnostics (and the export-wall start point) from the 30/15 deg
    fallback in variational._design_angles_rad, not from the chart
    (RW-S06-06).  Moving RAO_ENG13 to 5.0 is an experiment-record change that
    needs the slow family test re-run; when it lands, restore the direct
    argfile comparison here.
    """
    from lrekit.components.nozzle.geometry import rao_chart_domain_status
    from lrekit.core.gas_dynamics import expansion_ratio_from_pressure
    from lrekit.paths import repository_root
    from lrekit.thermochemistry.propellants import get_propellant

    assert "rao_eng13_fullconv" in fam.OPTIONAL_FAMILIES
    assert "rao_eng13_fullconv" not in fam.FAMILIES
    args = {}
    path = repository_root() / "examples" / "cli" / "test_13kn_rao_bvp_flowfield.args"
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].startswith("--"):
            args[parts[0]] = parts[1]
    cfg = fam.RAO_ENG13
    pc = float(args["--pc"])
    eps_matched, _ = expansion_ratio_from_pressure(
        pc, float(args["--pa-over-p0"]) * pc, get_propellant("LOX/RP-1").gamma
    )
    assert eps_matched == pytest.approx(4.5235, abs=5e-5)
    assert cfg["epsilon"] == round(eps_matched, 3) == 4.524
    # D-02: the frozen CFD point is off the held chart, the argfile point is on it.
    assert rao_chart_domain_status(cfg["epsilon"], cfg["length_pct"])["in_domain"] is False
    assert rao_chart_domain_status(
        float(args["--epsilon"]), float(args["--length-pct"])
    )["in_domain"] is True
    assert cfg["pa_over_p0"] == float(args["--pa-over-p0"])
    assert cfg["length_pct"] == float(args["--length-pct"])
    assert cfg["throat_upstream_radius_factor"] == float(args["--ru-factor"])
    assert fam.ENG13_CONTRACTION_RATIO == float(args["--contraction-ratio"])
    assert args["--propellant"] == "LOX/RP-1"
    assert cfg["gamma"] == get_propellant("LOX/RP-1").gamma == 1.24
    assert cfg["solver_backend"] == "jax"


def test_convergent_arc_matches_bell_nozzle_contour():
    from lrekit.components.nozzle.geometry import bell_nozzle_contour

    c = bell_nozzle_contour(**fam.TOP_E10)
    xc, yc = fam.convergent_arc(fam.TOP_E10["Rt"], 1.5)
    np.testing.assert_allclose(xc, c["x_conv"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(yc, c["y_conv"], rtol=0, atol=1e-15)


@pytest.mark.slow
def test_rao_eng13_contour_arrays_follow_the_solved_wall():
    x, r, labels, throat, meta = fam.rao_eng13_contour_arrays()
    rt = 0.02
    assert all(meta["gates"].values())
    assert meta["config"]["solver_backend"] == "jax"
    assert r[throat] == pytest.approx(rt) and x[throat] == pytest.approx(0.0, abs=1e-15)
    assert r[0] == pytest.approx(rt * math.sqrt(fam.ENG13_CONTRACTION_RATIO), rel=1e-12)
    nodes = np.asarray(meta["wall_nodes_over_rt"])
    bell = np.array([lab == "bell" for lab in labels])
    xb, rb = np.asarray(x)[bell] / rt, np.asarray(r)[bell] / rt
    np.testing.assert_allclose(np.interp(nodes[:, 0], xb, rb), nodes[:, 1], atol=1e-9)
    assert nodes[-1, 1] == pytest.approx(math.sqrt(fam.RAO_ENG13["epsilon"]), rel=1e-4)
    assert meta["node_chord_vs_mean_angle_max_deg"] < 0.1
    contour = fam.contour_from_arrays(x, r, labels, throat)
    assert contour["section_names"] == ["cone", "upstream_arc", "downstream_arc", "bell"]
