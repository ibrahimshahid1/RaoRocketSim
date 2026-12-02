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


def test_v1_template_and_out_default():
    assert w.TEMPLATE_VERSION == 1 and w.MANIFEST_SCHEMA == "raosim.moc_ext.e13.case_manifest.v1"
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
