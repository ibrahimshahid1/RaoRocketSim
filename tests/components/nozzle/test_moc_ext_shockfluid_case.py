"""Static checks of the opt-in E13 shockFluid case writer (scripts/, not library code).

Prototype pending decision D1: if D1 is not option (a), the script and this test may be removed.
Uses a synthetic contour; never runs OpenFOAM or any other process.
"""

from lrekit.paths import repository_root as _repository_root
import importlib.util
import io
import json
import math
import os
import re
import subprocess

import numpy as np
import pytest

ROOT = str(_repository_root())
_SPEC = importlib.util.spec_from_file_location(
    "moc_ext_e13_write_shockfluid_case",
    os.path.join(ROOT, "tests", "experiments", "nozzle", "moc_ext_e13_write_shockfluid_case.py"))
w = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(w)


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
    cfg = dict(Rt=1.0, epsilon=rE**2, gamma=1.23, pa_over_p0=0.0, length_pct=80.0,
               throat_upstream_radius_factor=1.5, throat_downstream_radius_factor=Rd, n_control=8, n_kernel=8,
               kernel_dtheta_limit_deg=0.5, starting_line_method="kliegel_levine")
    return dict(wall_raw=wall, theta_B=tb, B=(xB, rB), E=(xE, rE), E_state=dict(M=2.5, theta_rad=0.14),
                B_state=dict(M=1.9, theta_rad=tb), D=(1.0, 1.0), thrust_coefficient=1.5, Rt=Rt, Rd=Rd, Ru=1.5,
                gamma=1.23, epsilon=rE**2, config=cfg, kind="synthetic", files={})


@pytest.fixture(scope="module")
def built():
    p = dict(w.DEFAULTS, coarse_dx_rt=0.05, turn_limit_deg=0.5, coarse_nr=4, gamma=1.23)
    src = _synthetic_src()
    X, R, sec, geo = w.build_wall(src, p)
    nx1 = np.ones(len(X) - 1, dtype=int)
    return p, src, X, R, sec, geo, nx1


def test_geometry_policies(built):
    p, src, X, R, sec, geo, nx1 = built
    assert geo["polyline_turn_ok"] and geo["segment_ratio_ok"] and geo["throat_is_station"]
    assert np.all(np.diff(X) > 0)
    assert X[-1] == pytest.approx(src["E"][0]) and R[-1] == pytest.approx(src["E"][1])
    assert geo["contraction_area_ratio"] == pytest.approx(p["contraction_ratio"])


@pytest.mark.parametrize("level,factor", [("L1_coarse", 1), ("L2_medium", 2)])
def test_package_static_checks_and_determinism(built, tmp_path, monkeypatch, level, factor):
    p, src, X, R, sec, geo, nx1 = built

    def _no_process(*a, **k):
        raise AssertionError("writer spawned a process")
    monkeypatch.setattr(subprocess, "Popen", _no_process)
    files, man, mesh = w.build_package(src, p, level, factor, X, R, sec, geo, nx1)
    files2, _, _ = w.build_package(src, p, level, factor, X, R, sec, geo, nx1)
    assert files == files2
    chk = man["static_checks"]
    assert chk["all_pass"], chk
    assert chk["face_orientation_matches_v13_tutorial_pattern"]
    assert chk["function_patch_references_exist"] and chk["sample_points_inside_domain"]
    assert "system/functions" in files
    assert chk["block_volume_vs_analytic_max_rel"] < 1e-12
    assert chk["n_cells"] == (len(X) - 1) * factor * p["coarse_nr"] * factor
    assert man["solver_executed"] is False and man["runtime_version_verified"] is False
    assert man["status_label"] == w.STATUS_LABEL
    dest = tmp_path / level
    w.write_case(files, str(dest))
    for rel, txt in files.items():
        assert (dest / rel).read_text(encoding="utf-8") == txt
        assert man["artifact_sha256"].get(rel, w.sha256_bytes(txt.encode())) == w.sha256_bytes(txt.encode())


def test_static_checks_detect_defects(built):
    p, src, X, R, sec, geo, nx1 = built
    files, man, mesh = w.build_package(src, p, "L1_coarse", 1, X, R, sec, geo, nx1)
    half = 0.5 * math.radians(p["wedge_total_deg"])
    F = w.faces_of(len(X) - 1)
    args = (mesh["V"], mesh["Bk"], F, mesh["nx"], mesh["nr"], half, X, R)
    bad = dict(files)
    bad["0/U"] = bad["0/U"].replace("    wall\n    {\n        type            slip;\n    }\n", "")
    assert not w.static_checks(bad, *args)["patch_sets_identical"]
    bad = dict(files)
    bad["0/T"] = bad["0/T"].replace("T0              uniform", "Tzero           uniform")
    assert not w.static_checks(bad, *args)["bc_required_entries_present"]
    bad = dict(files)
    bad["system/fvSchemes"] = bad["system/fvSchemes"].replace("default         Euler;\n}", "default         Euler;\n")
    assert not w.static_checks(bad, *args)["braces_balanced_and_parsed"]
    flipped = [(b[3], b[2], b[1], b[0], b[7], b[6], b[5], b[4]) for b in mesh["Bk"]]
    assert not w.static_checks(files, mesh["V"], flipped, F, mesh["nx"], mesh["nr"], half, X, R)["block_volumes_positive"]
    assert w.balance_ok("a { b (1 2); }") and not w.balance_ok("a { b (1 2; }")


# --------------------------------------------------------------------------- writer v1 (rev2 B1)
def _l1(built, level="L1_coarse", factor=1, spec=None):
    p, src, X, R, sec, geo, nx1 = built
    return w.build_package(src, p, level, factor, X, R, sec, geo, nx1, spec)


def test_v2_template_and_out_default():
    assert w.TEMPLATE_VERSION == 2 and w.MANIFEST_SCHEMA == "raosim.moc_ext.e13.case_manifest.v2"
    rev2 = os.path.join(ROOT, "builds", "moc_extensions_plan_2026-11-21", "rev2", "opus_b_B1")
    assert os.path.commonpath([w.OUT_DEFAULT, rev2]) == rev2
    with pytest.raises(SystemExit):
        w.main(["--out", os.path.join(ROOT, "builds", "moc_extensions_plan_2026-11-21", "opus_b", "e13")])


def test_no_forbidden_function_objects_and_injection(built):
    files, man, mesh = _l1(built)
    chk = man["static_checks"]
    assert chk["transport_mu_zero"] is True and chk["forbidden_function_objects"] == []
    assert chk["no_forbidden_function_objects_when_mu_zero"] and chk["all_pass"]
    assert "forces" not in files["system/functions"].lower()
    args = (mesh["V"], mesh["Bk"], w.faces_of(len(mesh["X"]) - 1), mesh["nx"], mesh["nr"], mesh["half"],
            mesh["X"], mesh["R"])
    bad = dict(files)
    bad["system/functions"] = bad["system/functions"].replace(
        "#includeFunc MachNo", "#includeFunc forcesCompressible(name=wallForces, patches=(wall), CofR=(0 0 0), "
                               "pitchAxis=(0 1 0))\n\n#includeFunc MachNo")
    res = w.static_checks(bad, *args)
    assert res["forbidden_function_objects"] == ["system/functions: forcesCompressible"]
    assert not res["no_forbidden_function_objects_when_mu_zero"] and not res["all_pass"]
    bad = dict(files)
    bad["system/functions"] = bad["system/functions"].replace(
        "#includeFunc MachNo", "wallShear\n{\n    type wallShearStress;\n}\n\n#includeFunc MachNo")
    assert not w.static_checks(bad, *args)["no_forbidden_function_objects_when_mu_zero"]
    suth = dict(files)
    suth["constant/physicalProperties"] = suth["constant/physicalProperties"].replace(
        "transport       const;", "transport       sutherland;").replace(
        "mu              0;\n        Pr              1;", "As              0;\n        Ts              110.4;")
    assert w.transport_mu_zero(suth) is True


def test_wall_face_table_and_closure(built):
    for level, factor in (("L1_coarse", 1), ("L2_medium", 2)):
        files, man, mesh = _l1(built, level, factor)
        X, R, half = mesh["X"], mesh["R"], mesh["half"]
        wt = np.load(io.BytesIO(mesh["wall_faces_npz"]), allow_pickle=False)
        assert {"x_a_m", "r_a_m", "x_b_m", "r_b_m", "Sf_m2", "centre_m"} <= set(wt.files)
        Sf = wt["Sf_m2"]
        assert len(Sf) == int(mesh["nx"].sum())
        expected = (R[0] ** 2 - R[-1] ** 2) * math.sin(2 * half) / 2
        assert abs(Sf[:, 0].sum() - expected) <= 1e-12 * abs(expected)
        assert np.all(Sf[:, 1] > 0) and np.all(np.diff(wt["x_a_m"]) > 0)
        assert np.array_equal(wt["x_b_m"][:-1], wt["x_a_m"][1:])
        c = man["geometry"]["closed_surface_check"]
        assert c["closed_surface_rel"] < 1e-12 and c["wall_sum_Sf_x_rel_err"] < 1e-12 and c["wall_min_n_r"] > 0
        assert man["gates"]["wall_face_closure_passed"]
        assert man["geometry"]["wall_faces_npz_sha256"] == w.sha256_bytes(mesh["wall_faces_npz"])
        split = man["geometry"]["wall_face_split"]
        assert split["convergent"][1] == split["divergent"][0] and split["divergent"][1] == len(Sf)
        assert np.all(wt["x_b_m"][:split["convergent"][1]] <= 0) and np.all(wt["x_a_m"][split["divergent"][0]:] >= 0)


def test_manifest_v1_fields_stationarity_and_flow_through(built):
    files, man, mesh = _l1(built)
    for k in ("schema", "case_id", "family", "level", "refinement", "geometry", "gas", "inflow", "start_line_identity",
              "run_controls", "normalization", "outputs", "entry_evidence"):
        assert k in man, k
    rc = man["run_controls"]
    st = rc["stationarity"]
    assert st["mass_imbalance_max"] == 1e-4 and st["cf_drift_max"] == 1e-5
    assert st["window"] == "last flow_through_integral_s"
    assert rc["flow_through_integral_s"] > rc["flow_through_L_over_Ue_s"] > 0
    assert rc["end_time_s"] == pytest.approx(w.DEFAULTS["n_flow_through"] * rc["flow_through_integral_s"], rel=1e-15)
    assert rc["surface_write_interval_s"] == pytest.approx(0.05 * rc["flow_through_integral_s"], rel=1e-15)
    assert rc["field_write_interval_s"] == rc["flow_through_integral_s"]
    assert man["gas"]["transport"] == "const mu 0 (inviscid)"
    assert {e["status"] for e in man["entry_evidence"]} <= {"V13_SOURCE", "V13_TUTORIAL", "V13_ETC_TEMPLATE", "UNVERIFIED"}
    for e in man["entry_evidence"]:
        if e["status"] != "UNVERIFIED":
            assert re.search(r":\d+", e["evidence"]), e
    assert man["runtime_compatibility"].startswith("PENDING")
    names = {o["name"] for o in man["outputs"]}
    assert {"inletMassFlow", "outletMassFlow", "inletSurface", "outletSurface", "wallSurface", "MachNo", "gradp",
            "writeCellCentres", "exitPlaneLine", "axisLine"} <= names
    fn = files["system/functions"]
    assert fn.count("interpolate false;") == 3 and fn.count("surfaceFormat   vtk;") == 3
    assert "writeControl    adjustableRunTime;" in fn


def test_allrun_and_slurm_fail_fast(built):
    files, man, mesh = _l1(built)
    allrun, slurm = files["Allrun"], files["run_slurm.sbatch"]
    assert "runApplication blockMesh || {" in allrun and "exit 3" in allrun
    for script in (allrun, files["Allclean"]):
        assert 'cd "$(dirname "$0")" || exit 1' in script and "${0%/*}" not in script
        for bashism in ("[[", "function ", "source ", "==", "$((", "<(", "&>"):
            assert bashism not in script, bashism
    assert allrun.index("runApplication blockMesh") < allrun.index("runApplication checkMesh") < \
        allrun.index("runApplication foamRun")
    for pat in (w.CHECKMESH_OK_ERE, w.CHECKMESH_FAILED_ERE, w.END_ERE):
        assert f"'{pat}'" in allrun and f"'{pat}'" in slurm
    assert "set -eu" in slurm and slurm.index("blockMesh >") < slurm.index("checkMesh -allTopology")
    ok_log = "Checking geometry...\n    Mesh non-orthogonality OK.\n\nMesh OK.\n\nEnd\n"
    bad_log = "Checking geometry...\n ***Zero or negative cell volume detected.\n\nFailed 1 mesh checks.\n\nEnd\n"
    assert re.search(w.CHECKMESH_OK_ERE, ok_log, re.M) and not re.search(w.CHECKMESH_FAILED_ERE, ok_log, re.M)
    assert re.search(w.CHECKMESH_FAILED_ERE, bad_log, re.M) and not re.search(w.CHECKMESH_OK_ERE, bad_log, re.M)
    ref = os.path.join(w.PKG_DIR, "of13_refs", "applications_utilities_mesh_manipulation_checkMesh_checkMesh.C")
    if os.path.exists(ref):
        lines = open(ref).read().splitlines()
        assert 'Info<< "\\nMesh OK.\\n" << endl;' in lines[304] and '"\\nFailed " << nFailedChecks' in lines[308]
        assert lines[347].strip() == "return 0;"


def test_determinism_bytes(built, tmp_path):
    a = _l1(built)
    b = _l1(built)
    assert a[0] == b[0] and a[2]["wall_faces_npz"] == b[2]["wall_faces_npz"]
    for k, sub in enumerate(("a", "b")):
        f, _, m = (a, b)[k]
        w.write_case(f, str(tmp_path / sub), {w.WALL_FACES_NAME: m["wall_faces_npz"]})
    for rel in list(a[0]) + [w.WALL_FACES_NAME]:
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()


def test_comparison_plan_v1(built):
    files, man, mesh = _l1(built)
    p, src = built[0], built[1]
    plan = w.comparison_plan(src, [man])
    txt = json.dumps(plan)
    assert plan["schema"] == "raosim.moc_ext.e13.comparison_plan.v1"
    assert [pg["pdf_page"] for pg in plan["celik2008"]["pages"]] == [1, 2, 3, 4]
    assert plan["control_volume"]["identity"].startswith("J_out = J_in - W_x")
    q = plan["control_volume"]["quasi_1d_example"]
    assert round(q["J_in"], 3) == 2.587 and round(q["J_out"], 3) == 1.633 and round(q["W_x"], 3) == 0.954
    assert "x = x_E only" in plan["exit_mach"]["definition"]
    assert plan["stationarity"]["mass_imbalance_max"] == 1e-4 and plan["stationarity"]["cf_drift_max"] == 1e-5
    if plan["policy_source"] is not None:
        assert plan["policy_source"]["version"].startswith("rev2.1")
        assert "exactly three levels" in plan["agree_order_evidence"] and plan["cfd1a_matching"]["option_B"]
    assert "never U_MOC" in plan["u_moc"]["rule"]
    assert "t19 delta" not in txt.replace("t19 baseline-versus-refined delta is never U_MOC", "")


def test_flow_through_ratio_nozzleB_reported():
    try:
        src = w.load_source("refined")
    except (OSError, KeyError, RuntimeError):
        pytest.skip("t19 Nozzle-B source not available")
    p = dict(w.DEFAULTS, gamma=src["gamma"])
    X, R, sec, geo = w.build_wall(src, p)
    gas = w.gas_model(p)
    ft = w.flow_through(X, R, src["Rt"] * p["rt_m"], w.Q1D(gas, p["p0_pa"], p["T0_k"]))
    print("Nozzle-B integral flow-through / (L/U_exit) =", ft["ratio_integral_over_L_Ue"])
    assert math.isfinite(ft["ratio_integral_over_L_Ue"]) and ft["integral_s"] > 0


# --------------------------------------------------------------------------- template v2 (opus_c_fix F1-F6)
def _parsed(files, path):
    txt, _ = w.strip_internal_list(files[path])
    return w.parse_foam(txt)


def test_v2_inlet_u_direction_mixed_zz(built):
    files, man, mesh = _l1(built)
    inlet = _parsed(files, "0/U")["boundaryField"]["inlet"]
    assert inlet["type"] == ["directionMixed"]
    assert inlet["valueFraction"] == ["uniform", ["0", "0", "0", "0", "0", "1"]]
    assert inlet["refValue"] == ["uniform", ["0", "0", "0"]] and inlet["refGradient"] == ["uniform", ["0", "0", "0"]]
    assert man["static_checks"]["bc_required_entries_present"]
    assert "directionMixed" in man["boundary_conditions"]["inlet"] and "zeroGradient" not in files["0/U"].split(
        "inlet")[1].split("}")[0]
    for bad in ("pressureDirectedInletOutletVelocity", "pressureInletOutletVelocity"):
        assert bad not in files["0/U"]
    row = [e for e in man["entry_evidence"] if "directionMixed" in e["entry"]]
    assert row and row[0]["status"] == "UNVERIFIED" and "directionMixedFvPatchField.C:54-56" in row[0]["evidence"]
    bad = dict(files)
    bad["0/U"] = bad["0/U"].replace("valueFraction   uniform (0 0 0 0 0 1);", "")
    args = (mesh["V"], mesh["Bk"], w.faces_of(len(mesh["X"]) - 1), mesh["nx"], mesh["nr"], mesh["half"],
            mesh["X"], mesh["R"])
    assert not w.static_checks(bad, *args)["bc_required_entries_present"]


def test_v2_maxco_pimple_no_fvconstraints(built):
    for mode in ("production", "dryrun", "dryrun_probe"):
        files, man, mesh = _l1(built, spec=dict(run_mode=mode))
        assert "maxCo           0.2;" in files["system/controlDict"]
        assert re.search(r"^PIMPLE\n\{\}$", files["system/fvSolution"], re.M)
        assert "nOuterCorrectors" not in files["system/fvSolution"]
        assert not any(k.endswith("fvConstraints") for k in files)
        assert not any("limitTemperature" in t or "limitPressure" in t for k, t in files.items() if k != w.MANIFEST_NAME)
        mn = man["mesh_and_numerics"]
        assert mn["maxCo"] == 0.2 and "EMPIRICAL" in mn["maxCo_basis"] and "1/8" in mn["maxCo_basis"]
        assert "HALF the classical CFL" in mn["courant_definition"]
    p, src, X, R, sec, geo, nx1 = built
    files, man, _ = w.build_package(src, dict(p, max_co=0.15), "L1_coarse", 1, X, R, sec, geo, nx1)
    assert "maxCo           0.15;" in files["system/controlDict"] and man["mesh_and_numerics"]["maxCo"] == 0.15


def test_v2_timestep_estimate_shockfluid_half_cfl(built):
    p, src, X, R, sec, geo, nx1 = built
    half = 0.5 * math.radians(p["wedge_total_deg"])
    pp = dict(p, bc_gamma=p["gamma"])
    a = w.timestep_estimate(X, R, nx1, p["coarse_nr"], half, pp, 1.0, 1.0, 0.2)
    b = w.timestep_estimate(X, R, nx1, p["coarse_nr"], half, pp, 1.0, 1.0, 0.5)
    for key in ("meridional", "with_wedge_faces"):
        assert a[key]["dt_min_s"] == pytest.approx(0.4 * b[key]["dt_min_s"], rel=1e-14)
        assert a[key]["limiting_cell"] == b[key]["limiting_cell"]
    assert a["with_wedge_faces"]["dt_min_s"] <= a["meridional"]["dt_min_s"]
    assert "half the classical CFL" in a["method"] and a["max_co"] == 0.2
    # one subsonic cell by hand: Co/dt = 0.5(|u|+c)/dx + 0.25 c s_r/V (+ 0.5 c dx dr/V on the wedge faces)
    Xs, Rs = np.array([-0.2, -0.1]), np.array([1.2, 1.1])
    est = w.timestep_estimate(Xs, Rs, np.array([1]), 1, half, pp, 1.0, 1.0, 0.2)
    g, Rg = p["gamma"], w.R_UNIVERSAL / p["mol_weight"]
    rm = 1.15
    M = w.mach_from_area_ratio(rm ** 2, g, supersonic=False)
    T = p["T0_k"] / (1 + 0.5 * (g - 1) * M * M)
    c = math.sqrt(g * Rg * T)
    dx, dr = 0.1, rm
    V = dx * 0.5 * dr * dr * math.sin(2 * half)
    s_r = dx * 2 * math.sin(half) * dr
    val = 0.5 * (M * c + c) / dx + 0.25 * c * s_r / V
    assert est["meridional"]["dt_min_s"] == pytest.approx(0.2 / val, rel=1e-12)
    assert est["with_wedge_faces"]["dt_min_s"] == pytest.approx(0.2 / (val + 0.5 * c * dx * dr / V), rel=1e-12)


def _internal(files, path, vector=False):
    txt = files[path]
    m = w.INTERNAL_LIST_RE.search(txt)
    rows = m.group(3).strip("\n").split("\n")
    if vector:
        return np.array([[float(v) for v in r.strip("()").split()] for r in rows])
    return np.array([float(r) for r in rows])


def test_v2_q1d_initial_fields(built):
    for level, factor in (("L1_coarse", 1), ("L2_medium", 2)):
        files, man, mesh = _l1(built, level, factor)
        n = man["static_checks"]["n_cells"]
        p, T, U = _internal(files, "0/p"), _internal(files, "0/T"), _internal(files, "0/U", True)
        assert len(p) == len(T) == len(U) == n
        assert man["static_checks"]["internal_field_lists_ok"]
        assert man["static_checks"]["internal_field_lists"]["0/U"] == ["vector", n, n]
        assert np.all(U[:, 2] == 0.0)
        p0, T0 = built[0]["p0_pa"], built[0]["T0_k"]
        assert T.max() <= T0 and p.max() <= p0 and T.min() > 0 and p.min() > 0
        nx, nr = mesh["nx"], int(mesh["nr"])
        assert np.all(nx == factor)
        # one axial cell per block x factor: rows j are contiguous per block (cell = offset_k + i + nx_k j)
        rows = np.zeros((nr, int(nx.sum())))
        off, col = 0, 0
        for k, nk in enumerate(nx):
            blk = p[off:off + nk * nr].reshape(nr, nk)
            rows[:, col:col + nk] = blk
            off += nk * nr
            col += nk
        assert np.all(np.diff(rows, axis=1) <= 1e-9 * p0), "p not monotone along radial rows"
        ic = man["initial_conditions"]
        assert ic["kind"] == "q1d_isentropic" and ic["T_max_k"] <= T0
        g = built[0]["gamma"]
        assert np.allclose(p / p0, (T / T0) ** (g / (g - 1)), rtol=1e-8)
        outp = _parsed(files, "0/p")["boundaryField"]["outlet"]["value"]
        outU = _parsed(files, "0/U")["boundaryField"]["outlet"]["value"]
        assert outp[0] == "nonuniform" and int(outp[2]) == nr and int(outU[2]) == nr
        assert float(outp[3][0]) < 0.2 * p0 and man["static_checks"]["nonuniform_list_lengths_ok"]


def test_v2_cell_centres_order_matches_block_layout(built):
    p, src, X, R, sec, geo, nx1 = built
    half = 0.5 * math.radians(p["wedge_total_deg"])
    V, Bk = w.vertices_of(X, R, half), w.blocks_of(len(X) - 1)
    nx = 2 * nx1
    C = w.cell_centres(V, Bk, nx, 3)
    assert C.shape == (int(nx.sum()) * 3, 3)
    first = C[:2 * 3]
    # block 0: i fastest -> (i0 j0), (i1 j0), (i0 j1), ...
    assert first[1, 0] > first[0, 0] and first[2, 1] > first[0, 1] and first[2, 0] == pytest.approx(first[0, 0])
    assert np.all(np.abs(C[:, 2]) < 1e-12)
    # the prism next to the axis: centroid of the triangle (2/3 of the radial height), not the vertex mean
    Vn = np.asarray(V)
    cp_ = w.cell_points(Vn[list(Bk[0])], 1, 1)
    cen = w.polyhedron_centroid(cp_)[0, 0]
    assert cen[1] == pytest.approx(2.0 / 3.0 * np.mean([R[0], R[1]]) * math.cos(half), rel=2e-2)


def test_v2_monitor_function_objects(built):
    for mode in ("production", "dryrun", "dryrun_probe"):
        files, man, mesh = _l1(built, spec=dict(run_mode=mode))
        fn = files["system/functions"]
        fos = w.function_objects(w.parse_foam(fn))
        names = [fo["name"] for fo in fos]
        for nm in w.MONITOR_NAMES:
            assert nm in names, nm
        assert names.index("exU") < names.index("pEx") < names.index("wallFxProbe")
        assert names.index("UzComponents") < names.index("UzSqr") < names.index("swirlMax")
        assert "readFields" not in fn and "0/ex" not in files
        vfv = [fo for fo in fos if fo.get("template") == "volFieldValue"]
        assert len(vfv) == 3 and all(fo["dict"]["cellZone"] == ["all"] for fo in vfv)
        assert man["static_checks"]["volFieldValue_cellZone_all"] and man["static_checks"]["function_templates_known"]
        assert "forces" not in fn.lower()
        out = {o["name"] for o in man["outputs"]}
        assert set(w.MONITOR_NAMES) <= out
        d = {fo["name"]: fo["dict"] for fo in fos if fo["kind"] == "dict"}
        assert d["swirlMax"]["executeInterval"] == d["UzComponents"]["executeInterval"] == d["swirlMax"]["writeInterval"]
        assert d["wallFxProbe"]["writeInterval"] == ["1"] and d["inletJ"]["weightField"] == ["phi"]
    bad = dict(files)
    bad["system/functions"] = bad["system/functions"].replace("    cellZone        all;\n", "", 1)
    args = (mesh["V"], mesh["Bk"], w.faces_of(len(mesh["X"]) - 1), mesh["nx"], mesh["nr"], mesh["half"],
            mesh["X"], mesh["R"])
    res = w.static_checks(bad, *args)
    assert not res["volFieldValue_cellZone_all"] and not res["all_pass"]


def test_v2_numerics_decisions_record(built):
    files, man, mesh = _l1(built)
    nd = man["numerics_decisions"]
    for k in ("courant_definition", "maxCo", "maxCo_basis", "kt_knp_bound", "inlet_velocity", "initial_conditions",
              "outer_correctors", "fv_constraints", "patch_group_warning", "cfd_moc_gap", "stationarity", "cost"):
        assert nd[k], k
    assert "INFERENCE" in nd["patch_group_warning"] and "OPEN" in nd["cfd_moc_gap"]
    assert "declined" in nd["initial_conditions"]
    assert isinstance(man["boundary_conditions"]["inlet_flow_angle_reference_deg"], float)


# --------------------------------------------------------------------------- fix-up pass (review MAJOR-1, MAJOR-3)
def test_fixup_inlet_angle_reference_is_area_average(built):
    p, src, X, R, sec, geo, nx1 = built
    for level, factor in (("L1_coarse", 1), ("L2_medium", 2)):
        files, man, mesh = _l1(built, level, factor)
        bc = man["boundary_conditions"]
        U = _internal(files, "0/U", True)
        nx, nr, half = mesh["nx"], int(mesh["nr"]), mesh["half"]
        _, Si = w.end_faces(np.asarray(X, float), np.asarray(R, float), nr, half, "inlet")
        a = np.linalg.norm(Si, axis=1)
        col = U[w.inlet_column_cells(nx, nr)]
        # the IC inlet column (what directionMixed extrapolates, i.e. the first inletU areaAverage row)
        ic_ang = math.degrees(math.atan2((a * col[:, 1]).sum(), (a * col[:, 0]).sum()))
        assert bc["inlet_flow_angle_ic_area_average_deg"] == pytest.approx(ic_ang, abs=1e-6)  # 10-digit 0/U
        # the reference is the same statistic, at the face centres
        assert bc["inlet_flow_angle_reference_deg"] == pytest.approx(ic_ang, abs=0.5)
        assert "sum |Sf|" in bc["inlet_flow_angle_reference_rule"]
        # the unweighted face mean is a different statistic and is kept only under its own name
        assert bc["inlet_flow_angle_face_mean_deg"] > bc["inlet_flow_angle_reference_deg"]
        assert "0.1 deg" in bc["inlet_flow_angle_revisit_trigger"]
        # the inlet column cells sit next to the inlet patch: minimal x in each radial row
        C = w.cell_centres(mesh["V"], mesh["Bk"], nx, nr)
        assert np.allclose(C[w.inlet_column_cells(nx, nr), 0], C[:, 0].min())


def test_fixup_slurm_time_from_step_estimate_and_chaining(built):
    files, man, mesh = _l1(built)
    sl = man["run_controls"]["slurm"]
    assert f"#SBATCH --time={sl['job_time_hms']}" in files["run_slurm.sbatch"]
    assert "--time=24:00:00" not in files["run_slurm.sbatch"] or sl["job_time_s"] == 86400
    assert "runTimeModifiable yes;" in files["system/controlDict"]
    # MEASURED-throughput estimates of review MAJOR-3: nozzleB L3 ~31 h, top L3 ~83 h on 16 ranks
    for cells, steps, ranks, h, jobs in ((497408, 1.83e6, 16, 31.0, 3), (679680, 3.58e6, 16, 83.0, 8),
                                         (31456, 0.5e6, 6, 1.4, 1)):
        pl = w.slurm_plan(cells, steps, ranks)
        assert pl["estimated_run_s"] / 3600 == pytest.approx(h, rel=0.05)
        assert pl["job_time_s"] <= 24 * 3600 and pl["expected_jobs"] == jobs
        usable = pl["expected_jobs"] * (pl["job_time_s"] - pl["stop_margin_s"])
        assert usable >= w.SLURM_BASIS["safety_factor"] * pl["estimated_run_s"]
        assert pl["max_jobs"] > pl["expected_jobs"]
    s = files["run_slurm.sbatch"]
    assert s.index("if [ -d processor0 ]") < s.index("blockMesh >") < s.index("decomposePar >")
    assert "set_stop_at writeNow" in s and "$RESUBMIT run_slurm.sbatch" in s
    assert s.index("$LAUNCH foamRun -parallel") < s.index("reconstructPar >")


def _fake_bin(d, name, body):
    path = d / name
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


def test_fixup_slurm_chained_restart_logic(built, tmp_path):
    """Run the rendered sbatch with fake OpenFOAM tools: job 1 is stopped by the writeNow watcher and resubmits,
    job 2 restarts from processor0/<latest> without blockMesh/decomposePar and finishes (reconstructPar)."""
    files, man, mesh = _l1(built)
    case = tmp_path / "case"
    (case / "system").mkdir(parents=True)
    (case / "system" / "controlDict").write_text(files["system/controlDict"])
    (case / "run_slurm.sbatch").write_text(files["run_slurm.sbatch"])
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for tool in ("blockMesh", "decomposePar", "checkMesh"):
        _fake_bin(bin_, tool, f'echo "{tool} $*" >> calls.log\n'
                  + ('mkdir -p processor0/0\n' if tool == "decomposePar" else "")
                  + ('printf "Mesh OK.\\n\\nEnd\\n"\n' if tool == "checkMesh" else 'echo End\n'))
    _fake_bin(bin_, "reconstructPar", 'echo "reconstructPar" >> calls.log\n')
    # fake solver: 'work' units persist across jobs; 1 unit per 0.1 s; stops on writeNow, finishes at 40 units
    _fake_bin(bin_, "fakerun", '''shift 0
echo "foamRun $*" >> calls.log
n=$(cat work 2>/dev/null || echo 0)
while [ "$n" -lt 40 ]; do
  sleep 0.1; n=$((n+1)); echo $n > work
  if grep -q '^stopAt          writeNow;' system/controlDict; then mkdir -p processor0/$n; echo "Time = $n"; echo End; exit 0; fi
done
mkdir -p processor0/$n; echo End
''')
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", WM_PROJECT_VERSION="13", RAOSIM_LAUNCHER="fakerun",
               RAOSIM_RESUBMIT="bash", RAOSIM_JOB_S="3", RAOSIM_MARGIN_S="1")
    env.pop("SLURM_SUBMIT_DIR", None)
    r = subprocess.run(["bash", "run_slurm.sbatch"], cwd=case, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    calls = (case / "calls.log").read_text().splitlines()
    assert calls.count("blockMesh ") == 1 and sum(c.startswith("decomposePar") for c in calls) == 1
    assert sum(c.startswith("foamRun") for c in calls) >= 2 and calls[-1] == "reconstructPar"
    assert "restart: processor0/ exists" in r.stdout
    assert int((case / ".raosim_job").read_text()) >= 2
    # stopAt is restored, and the controlDict is byte-identical to the rendered one
    assert (case / "system" / "controlDict").read_text() == files["system/controlDict"]
    assert sorted(int(d.name) for d in (case / "processor0").iterdir())[-1] == 40
    assert "=== job 2 start" in (case / "log.foamRun").read_text()
