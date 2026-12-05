"""Static checks of the CFD0 dry-run runner and result checker (tests/experiments/nozzle/moc_ext_cfd0_dry_run.py).

Never runs OpenFOAM or any other process (subprocess is monkeypatched).  The checker is scored on synthetic returned
trees written with B2's fixture writers (moc_ext_cfd_extract.write_*), which reproduce the cited OpenFOAM-13 layouts;
they are fixtures, not runtime evidence (B1 acceptance items vi and xi).
"""

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.experiments.nozzle import moc_ext_cfd0_dry_run as dry
from tests.experiments.nozzle import moc_ext_cfd_extract as cfdx

FAM, E13 = dry.FAM, dry.E13
MARK = "synthetic fixture (test_moc_ext_cfd0_dry_run)"
TARGET = "nozzleB_matched_L1/case"
BASE = dict(turn_limit_deg=0.5, coarse_dx_rt=0.05, coarse_nr=8)
L1_IDS = {"nozzleB_fullconv_L1", "nozzleB_matched_L1", "top_fullconv_L1", "janaf_fullconv_manufactured_L1",
          "kl_throat_R1p5_g1p23_L1", "kl_throat_R0p625_g1p4_L1"}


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


@pytest.fixture(scope="module")
def dryset(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cfd0")

    def _no_process(*a, **k):
        raise AssertionError("dry-run writer spawned a process")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "Popen", _no_process)
        src = _synthetic_src()
        p = dict(E13.DEFAULTS, gamma=src["gamma"])
        xs, rw, tw = FAM.choose_x_s(src, p)
        ppath = tmp / "plane.json"
        ppath.write_text(json.dumps(FAM.synthetic_inflow_plane("nozzleB", xs, rw, tw, src["gamma"])))
        plane = FAM.load_inflow_plane(str(ppath), allow_synthetic=True, case="nozzleB")
        npath = tmp / "nasa7.json"
        FAM.write_nasa7(str(npath), FAM.manufactured_nasa7_set())
        ctx = dict(nozzleB_src=src, p=p, base=BASE, nozzleB_plane=plane, top_plane=None,
                   nasa7=FAM.load_nasa7(str(npath)), include_l4_matched=False, kl_sensitivities=False,
                   inputs=str(tmp), ds=1e-4, top_plane_search_dir=str(tmp))
        out = tmp / "out"
        out.mkdir()
        man = dry.build_dry_run_set(str(out), ctx)
        yield dict(out=out, man=man, ctx=ctx, tmp=tmp)


def test_every_family_l1_case_and_probe(dryset):
    man = dryset["man"]
    got = {(e["case_id"], e["variant"]) for e in man["entries"]}
    assert got == {(c, v) for c in L1_IDS for v in ("case", "probe")}
    assert set(man["families_covered"]) == {"nozzleB_fullconv", "nozzleB_matched", "top_fullconv", "janaf_fullconv",
                                            "kl_throat"}
    assert [u["family"] for u in man["unavailable_families"]] == ["top_matched"]
    assert man["checker_status"] == dry.CHECKER_STATUS and man["runtime_compatibility"].startswith("PENDING")
    for e in man["entries"]:
        assert e["static_checks_all_pass"] and e["deterministic"], e["dir"]
        d = dryset["out"] / e["dir"]
        assert (d / "Allrun.dryrun").exists() and (d / E13.WALL_FACES_NAME).exists() and (d / E13.MANIFEST_NAME).exists()
        assert len(e["inlet_faces"]["centre_m"]) == e["n_inlet_faces"]
        assert np.all(np.diff(np.asarray(e["inlet_faces"]["centre_m"])[:, 1]) > 0)


def test_dry_run_controls_force_every_function_object(dryset):
    for e in dryset["man"]["entries"]:
        d = dryset["out"] / e["dir"]
        ctl = E13.parse_foam((d / "system/controlDict").read_text())
        assert ctl["adjustTimeStep"] == ["no"] and ctl["writeControl"] == ["timeStep"]
        dt, end = float(ctl["deltaT"][0]), float(ctl["endTime"][0])
        assert end / dt == pytest.approx(dry.N_STEPS, rel=1e-12) and int(ctl["writeInterval"][0]) <= dry.N_STEPS
        fw = e["forced_writes"]
        assert fw and all(v["writes_within_steps"] for v in fw.values()), fw
        declared = {o["name"] for o in e["outputs"]}
        assert declared == set(fw), (declared, set(fw))
        fn = (d / "system/functions").read_text()
        assert "adjustableRunTime" not in fn and E13.forbidden_function_objects({"system/functions": fn}) == []


def test_pex_chain_in_every_copy_and_no_ex_file(dryset):
    """Template v2: the uniform-ex pEx chain and the monitors are in every copy (production, dry run and probe);
    the v1 readFields probe and its 0/ex file are gone."""
    for e in dryset["man"]["entries"]:
        d = dryset["out"] / e["dir"]
        fn = (d / "system/functions").read_text()
        names = [fo["name"] for fo in E13.function_objects(E13.parse_foam(fn))]
        assert {"exU", "pEx", "wallFxProbe"} <= set(names) and "readEx" not in names
        assert names.index("exU") < names.index("pEx") < names.index("wallFxProbe")
        assert not (d / "0/ex").exists() and "readFields" not in fn
        assert "operation       areaNormalIntegrate;" in fn and "result          pEx;" in fn
        assert set(E13.MONITOR_NAMES) <= set(names)


def test_allrun_dryrun_is_posix_and_captures_logs(dryset):
    for e in dryset["man"]["entries"]:
        txt = (dryset["out"] / e["dir"] / "Allrun.dryrun").read_text()
        assert txt.startswith("#!/bin/sh\n") and 'cd "$(dirname "$0")" || exit 1' in txt and "${0%/*}" not in txt
        for bashism in ("[[", "function ", "source ", "==", "$((", "<(", "&>"):
            assert bashism not in txt, bashism
        for cmd in ("blockMesh > log.blockMesh 2>&1", "checkMesh -allTopology -allGeometry > log.checkMesh 2>&1",
                    "foamRun > log.foamRun 2>&1"):
            assert cmd in txt
        for pat in (E13.CHECKMESH_OK_ERE, E13.CHECKMESH_FAILED_ERE, E13.END_ERE):
            assert f"'{pat}'" in txt
        assert txt.index("blockMesh_clean=no") < txt.index("checkMesh -allTopology")
        assert E13.sha256_bytes(txt.encode()) == e["allrun_dryrun_sha256"]
    run = (dryset["out"] / "run_cfd0_dry_run.sh").read_text()
    assert run.startswith("#!/bin/sh\n") and "tar -czf cfd0_return.tar.gz" in run
    assert 'cd "$(dirname "$0")" || exit 1' in run and "${0%/*}" not in run
    for e in dryset["man"]["entries"]:
        assert f"    {e['dir']} \\" in run


def test_log_string_helpers():
    ok = "Checking topology...\n\nMesh OK.\n\nEnd\n"
    failed = "\nFailed 2 mesh checks.\n\nEnd\n"
    assert dry.check_mesh_result(ok) == "OK" and dry.check_mesh_result(failed) == "FAILED"
    assert dry.check_mesh_result("") == "ABSENT" and dry.check_mesh_result("Mesh OK.\nFailed 1 mesh checks.\n") == "FAILED"
    assert dry.has_fatal("--> FOAM FATAL ERROR: x") and dry.has_fatal("--> FOAM FATAL IO ERROR: y")
    assert not dry.has_fatal(ok) and dry.has_end(ok) and not dry.has_end("Ending soon\n")
    assert dry.janaf_clamp_count("attempt to use janafThermo<...> out of temperature range 200 -> 3800;  T = 150") == 1


def test_checker_manifest_entries(dryset):
    man = json.loads((dryset["out"] / dry.MANIFEST_NAME).read_text())
    ids = {c["id"] for c in man["criteria"]}
    assert {"blockMesh", "checkMesh", "foamRun", "function_outputs", "inlet_face_order", "wall_face_table"} <= ids
    assert set(dry.COUNTED) == ids - {"inviscid_path"}
    assert man["unverified_checklist"] and all(u["entry"] for u in man["unverified_checklist"])
    assert man["checker"]["reader_module"]["sha256"] == E13.sha256_file(cfdx.__file__)
    for e in man["entries"]:
        sf = np.asarray(e["inlet_faces"]["Sf_m2"])
        assert sf.shape == (e["n_inlet_faces"], 3) and np.all(sf[:, 0] < 0) and np.all(sf[:, 1:] == 0)


# --------------------------------------------------------------------------- synthetic returned trees
def _collapse(f):
    out = [v for k, v in enumerate(f) if v != f[k - 1]]
    return out


def _mesh(d, e, inlet_perm=None, wall_perm=None):
    """Boundary faces of the case on the structured (u, v, w) grid of the wall-face table, written as an ASCII
    polyMesh (patch order inlet, outlet, wall, wedgeFront, wedgeBack; no internal faces)."""
    with np.load(d / E13.WALL_FACES_NAME) as z:
        xa, ra, xb, rb = (np.asarray(z[k]) for k in ("x_a_m", "r_a_m", "x_b_m", "r_b_m"))
    xs, rs = np.r_[xa, xb[-1]], np.r_[ra, rb[-1]]
    nr, h, nw = e["n_inlet_faces"], e["half_angle_rad"], len(xa)
    pts, idx = [], {}

    def P(s, j, w):
        key = ("a", s) if j == 0 else (s, j, w)
        if key not in idx:
            idx[key] = len(pts)
            v = j / nr
            pts.append((xs[s], v * rs[s] * math.cos(h), v * (2 * w - 1) * rs[s] * math.sin(h)))
        return idx[key]
    cell = lambda k, j: k * nr + j  # noqa: E731
    F = dict(inlet=[(_collapse([P(0, j, 0), P(0, j, 1), P(0, j + 1, 1), P(0, j + 1, 0)]), cell(0, j)) for j in range(nr)],
             outlet=[(_collapse([P(nw, j, 0), P(nw, j + 1, 0), P(nw, j + 1, 1), P(nw, j, 1)]), cell(nw - 1, j))
                     for j in range(nr)],
             wall=[([P(k, nr, 0), P(k, nr, 1), P(k + 1, nr, 1), P(k + 1, nr, 0)], cell(k, nr - 1)) for k in range(nw)],
             wedgeFront=[([P(k, j, 0), P(k, j + 1, 0), P(k + 1, j + 1, 0), P(k + 1, j, 0)], cell(k, j))
                         for k in range(nw) for j in range(nr)],
             wedgeBack=[([P(k, j, 1), P(k + 1, j, 1), P(k + 1, j + 1, 1), P(k, j + 1, 1)], cell(k, j))
                        for k in range(nw) for j in range(nr)])
    if inlet_perm is not None:
        F["inlet"] = [F["inlet"][i] for i in inlet_perm]
    if wall_perm is not None:
        F["wall"] = [F["wall"][i] for i in wall_perm]
    faces, owner, bnd = [], [], []
    for name, typ in zip(E13.PATCHES, ("patch", "patch", "wall", "wedge", "wedge")):
        bnd.append(dict(name=name, type=typ, nFaces=len(F[name]), startFace=len(faces), inGroups=typ == "wall"))
        faces += [f for f, _ in F[name]]
        owner += [c for _, c in F[name]]
    pts = np.array(pts, float)
    cfdx.write_poly_mesh(d / "constant" / "polyMesh", points=pts, faces=faces, owner=owner, neighbour=[], boundary=bnd,
                         n_cells=nw * nr)
    return pts, {k: [f for f, _ in v] for k, v in F.items()}


def _vtk(path, pts, faces):
    idx = sorted({v for f in faces for v in f})
    m = {v: i for i, v in enumerate(idx)}
    n = len(faces)
    cd = dict(p=np.full(n, 2.0e5), T=np.full(n, 2500.0), U=np.tile([1500.0, 10.0, 0.0], (n, 1)), rho=np.full(n, 0.3))
    cfdx.write_vtk_polydata(path, pts[idx], [[m[v] for v in f] for f in faces], cd)


def _write_return(d, e, inlet_perm=None, wall_perm=None, vtk_inlet_perm=None):
    d = Path(d)
    (d / "log.blockMesh").write_text(f"/* {MARK} */\nCreating block mesh topology\nWriting polyMesh\n\nEnd\n\n")
    (d / "log.checkMesh").write_text(f"/* {MARK} */\nChecking geometry...\n\nMesh OK.\n\nEnd\n\n")
    (d / "log.foamRun").write_text(f"/* {MARK} */\nTime = 1\n\nEnd\n\n")
    (d / dry.STATUS_NAME).write_text(f"case_id={e['case_id']}\nvariant={e['variant']}\nWM_PROJECT_VERSION=13\n"
                                     "blockMesh_exit=0\nblockMesh_clean=yes\ncheckMesh_exit=0\ncheckMesh_result=OK\n"
                                     "foamRun_exit=0\nfoamRun_fatal=no\n")
    pts, F = _mesh(d, e, inlet_perm, wall_perm)
    vf = dict(F)
    if vtk_inlet_perm is not None:
        vf["inlet"] = [F["inlet"][i] for i in vtk_inlet_perm]
    dt, n = e["delta_t_s"], e["n_steps"]
    steps = [dt * k for k in range(1, n + 1)]
    writes = [f"{dt * k:.8g}" for k in range(e["write_every_steps"], n + 1, e["write_every_steps"])]
    for o in e["outputs"]:
        for pat in o["expected_relative_paths"]:
            if pat.endswith(".dat"):
                vec = "areaNormalIntegrate" in o["type"]
                cfdx.write_dat_history(d / pat.replace("<startTime>", "0"), selection="patch(x)", n_faces=1, area=1.0,
                                       columns=["op(f)"], times=steps,
                                       values=[[(1.0, 0.0, 0.0)] if vec else [1.0] for _ in steps])
                continue
            for t in writes:
                rel = d / pat.replace("<time>", t).replace("<writeTime>", t)
                if rel.suffix == ".vtk":
                    _vtk(rel, pts, vf[rel.stem])
                elif o["type"].startswith("sets"):
                    cfdx.write_raw_set(rel.with_name("line.xy"), ["y", "p", "T"], [[0.0, 1.0, 2.0], [0.1, 1.0, 2.0]])
                else:
                    vec = rel.name in ("C", "gradp", "pEx")
                    cfdx.write_foam_field(rel, name=rel.name, cls="volVectorField" if vec else "volScalarField",
                                          internal=np.array([1.0, 0.0, 0.0]) if vec else np.float64(1.0))


@pytest.fixture(scope="module")
def good_tree(dryset, tmp_path_factory):
    root = tmp_path_factory.mktemp("cfd0_return") / "good"
    shutil.copytree(dryset["out"], root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("process spawned")))
        for e in dryset["man"]["entries"]:
            _write_return(root / e["dir"], e)
    return root


def _entry(dryset, d=TARGET):
    return next(e for e in dryset["man"]["entries"] if e["dir"] == d)


def _variant(good_tree, tmp_path, name):
    root = tmp_path / name
    shutil.copytree(good_tree, root)
    return root


def _check(root):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("process spawned")))
        return dry.check_cfd0_return(str(root))


def test_checker_pass_on_good_tree(good_tree, tmp_path):
    root = _variant(good_tree, tmp_path, "pass")
    res = _check(root)
    assert res["status"] == "PASS" and res["probe_status"] == "PASS", res["failed_criteria"]
    assert res["synthetic_fixture_detected"] and res["input_kind"].startswith("synthetic")
    assert res["runtime_compatibility"].startswith("PENDING") and res["processes_spawned"] == 0
    assert (root / dry.RESULT_NAME).exists()
    assert json.loads((root / dry.RESULT_NAME).read_text())["status"] == "PASS"
    assert set(res["status_by_case"]) == L1_IDS
    for r in res["entries"]:
        assert all(r["criteria"][c]["status"] == "PASS" for c in dry.COUNTED), (r["dir"], r["criteria"])
        assert r["criteria"]["inviscid_path"]["status"] == "UNVERIFIED"
        fo = r["criteria"]["function_outputs"]["outputs"]
        assert all(v["status"] in ("PASS", "NO_FILE_EXPECTED") for v in fo.values())
        for k in ("polyMesh", "surface"):
            assert r["criteria"]["inlet_face_order"][k]["order_matches"]
            assert r["criteria"]["wall_face_table"][k]["order_matches"]
        wt = r["criteria"]["wall_face_table"]["polyMesh"]
        assert wt["sum_Sf_x_written"] == pytest.approx(wt["sum_Sf_x_analytic"], rel=1e-10)


def _mutate_fatal(root, e):
    with open(root / TARGET / "log.foamRun", "a") as f:
        f.write("\n--> FOAM FATAL ERROR: (synthetic)\n")


def _mutate_checkmesh(root, e):
    p = root / TARGET / "log.checkMesh"
    p.write_text(p.read_text().replace("Mesh OK.", "Failed 1 mesh checks."))


def _mutate_missing_output(root, e):
    shutil.rmtree(root / TARGET / "postProcessing" / "outletMassFlow")


def _mutate_inlet_order(root, e):
    perm = list(range(e["n_inlet_faces"]))
    perm[3], perm[4] = perm[4], perm[3]
    _write_return(root / TARGET, e, inlet_perm=perm)


@pytest.mark.parametrize("mutation, criterion", [(_mutate_fatal, "foamRun"), (_mutate_checkmesh, "checkMesh"),
                                                 (_mutate_missing_output, "function_outputs"),
                                                 (_mutate_inlet_order, "inlet_face_order")])
def test_checker_fails_on_defective_tree(dryset, good_tree, tmp_path, mutation, criterion):
    root = _variant(good_tree, tmp_path, mutation.__name__)
    mutation(root, _entry(dryset))
    res = _check(root)
    assert res["status"] == "FAIL"
    assert res["failed_criteria"] == {TARGET: [criterion]}, res["failed_criteria"]
    assert res["status_by_case"]["nozzleB_matched_L1"] == "FAIL"
    if criterion == "function_outputs":
        fo = next(r for r in res["entries"] if r["dir"] == TARGET)["criteria"]["function_outputs"]["outputs"]
        assert [k for k, v in fo.items() if v["status"] == "FAIL"] == ["outletMassFlow"]
    if criterion == "inlet_face_order":
        io = next(r for r in res["entries"] if r["dir"] == TARGET)["criteria"]["inlet_face_order"]
        assert io["polyMesh"]["status"] == "FAIL" and not io["polyMesh"]["order_matches"]
        assert io["surface"]["status"] == "FAIL"


def test_checker_fails_on_other_defects(dryset, good_tree, tmp_path):
    e = _entry(dryset)
    root = _variant(good_tree, tmp_path, "vtk_inlet")
    perm = list(range(e["n_inlet_faces"]))[::-1]
    _write_return(root / TARGET, e, vtk_inlet_perm=perm)
    res = _check(root)
    io = next(r for r in res["entries"] if r["dir"] == TARGET)["criteria"]["inlet_face_order"]
    assert res["failed_criteria"] == {TARGET: ["inlet_face_order"]}
    assert io["polyMesh"]["status"] == "PASS" and io["surface"]["status"] == "FAIL"
    root = _variant(good_tree, tmp_path, "wall")
    perm = list(range(e["n_wall_faces"]))
    perm[10], perm[11] = perm[11], perm[10]
    _write_return(root / TARGET, e, wall_perm=perm)
    assert _check(root)["failed_criteria"] == {TARGET: ["wall_face_table"]}
    root = _variant(good_tree, tmp_path, "env")
    st = root / TARGET / dry.STATUS_NAME
    st.write_text(st.read_text().replace("WM_PROJECT_VERSION=13", "WM_PROJECT_VERSION=12"))
    assert _check(root)["failed_criteria"] == {TARGET: ["environment"]}
    root = _variant(good_tree, tmp_path, "identity")
    with open(root / TARGET / "Allrun.dryrun", "a") as f:
        f.write("# edited\n")
    assert _check(root)["failed_criteria"] == {TARGET: ["identity"]}
    root = _variant(good_tree, tmp_path, "missing_dir")
    shutil.rmtree(root / TARGET)
    res = _check(root)
    assert res["status"] == "FAIL" and res["failed_criteria"] == {TARGET: list(dry.COUNTED)}
    root = _variant(good_tree, tmp_path, "blockmesh")
    p = root / TARGET / "log.blockMesh"
    p.write_text(p.read_text().replace("\nEnd\n", "\n"))
    assert _check(root)["failed_criteria"] == {TARGET: ["blockMesh"]}


def test_probe_failure_does_not_fail_main(good_tree, tmp_path):
    root = _variant(good_tree, tmp_path, "probe")
    shutil.rmtree(root / "nozzleB_matched_L1" / "probe" / "postProcessing" / "wallFxProbe")
    res = _check(root)
    assert res["status"] == "PASS" and res["probe_status"] == "FAIL"
    assert res["failed_criteria"] == {"nozzleB_matched_L1/probe": ["function_outputs"]}


def test_checker_reads_through_b2_module(good_tree, tmp_path, monkeypatch):
    assert dry.X is cfdx
    names = ("read_poly_mesh", "read_vtk_polydata", "read_dat_history", "read_raw_set", "read_vol_field",
             "read_wall_face_table", "face_data_from_vtk", "vtk_tolerances", "compare_face_table", "compare_wall_faces")
    calls = dict.fromkeys(names, 0)
    for n in names:
        fn = getattr(cfdx, n)

        def spy(*a, _fn=fn, _n=n, **k):
            calls[_n] += 1
            return _fn(*a, **k)
        monkeypatch.setattr(cfdx, n, spy)
    root = _variant(good_tree, tmp_path, "spy")
    assert _check(root)["status"] == "PASS"
    assert all(v > 0 for v in calls.values()), calls
    assert calls["read_poly_mesh"] == calls["read_wall_face_table"] == len(L1_IDS) * 2
    src = Path(dry.__file__).read_text()
    for token in ("# vtk DataFile", "POLYGONS", "FoamFile", "CELL_DATA"):
        assert token not in src, token


def test_dry_run_set_deterministic(dryset, tmp_path):
    out2 = tmp_path / "out2"
    out2.mkdir()
    dry.build_dry_run_set(str(out2), dryset["ctx"], determinism=False)
    a, b = dryset["out"], out2
    files_a = sorted(str(p.relative_to(a)) for p in a.rglob("*") if p.is_file())
    files_b = sorted(str(p.relative_to(b)) for p in b.rglob("*") if p.is_file())
    assert files_a == files_b
    for rel in files_a:
        if rel == dry.MANIFEST_NAME:
            ma, mb = json.loads((a / rel).read_text()), json.loads((b / rel).read_text())
            for e in ma["entries"] + mb["entries"]:
                e.pop("deterministic")
            assert ma == mb
        else:
            assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
