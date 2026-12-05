"""CFD0 dry-run runner and result checker (rev2 work package B1).

For every family's L1 case: a copy with fixed deltaT and about 10 steps in which every function object writes at
least once, and a probe copy.  Since writer template v2 every copy (and every production case) carries the pEx
chain (uniform ex + multiply + surfaceFieldValue areaNormalIntegrate) and the swirl/positivity monitors; the probe
copy is kept as a second identical-functions copy so that the checker layout is unchanged.
Each copy gets an Allrun.dryrun POSIX sh script; run_cfd0_dry_run.sh runs them all and packs the logs, the
postProcessing trees, polyMesh and time directories into cfd0_return.tar.gz for the user to return.

The checker (check_cfd0_return, --check) scores the returned tree per CFD0_CRITERIA and case and writes
cfd0_result.json.  Logs are parsed with B1's log strings (E13 writer); postProcessing, time directories, polyMesh and
the wall-face table are read only through B2's reader module moc_ext_cfd_extract (accepted:
verify_opus_b_B2_B2_r0 PASS).

Write-only and read-only: never runs OpenFOAM or any other process.  Runtime compatibility is PENDING the user's
CFD0 run.

.venv-jax/bin/python tests/experiments/nozzle/moc_ext_cfd0_dry_run.py [--nozzleB-plane auto|synthetic|PATH]
    [--nasa7-json PATH] | --check RETURN_DIR [--manifest PATH] [--result PATH]
"""
from __future__ import annotations

from lrekit.paths import repository_root as _repository_root

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = str(_repository_root())
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tests.experiments.nozzle import moc_ext_cfd_case_families as FAM  # noqa: E402
from tests.experiments.nozzle import moc_ext_cfd_extract as X  # noqa: E402

E13 = FAM.E13
OUT_DEFAULT = os.path.join(FAM.PKG, "cfd0_dry_run")
MANIFEST_NAME = "cfd0_dry_run_manifest.json"
RESULT_NAME = "cfd0_result.json"
STATUS_NAME = "cfd0_status.txt"
CHECK_SCHEMA = "raosim.moc_ext.cfd0_dry_run.check.v1"
N_STEPS, WRITE_EVERY = 10, 5
CHECKER_STATUS = "READY (B2 reader moc_ext_cfd_extract accepted: verify_opus_b_B2_B2_r0 PASS)"
TEMPLATE_DEFAULT_CONTROLS = {
    "patchFlowRate": ("timeStep", 1, "etc surfaceFieldValue/surfaceValue.cfg:12-13"),
    "patchIntegrate": ("timeStep", 1, "etc surfaceFieldValue/surfaceValue.cfg:12-13"),
    "MachNo": ("writeTime", None, "etc fields/MachNo:19-20"),
    "grad": ("writeTime", None, "etc fields/grad:18-19"),
    "writeCellCentres": ("writeTime", None, "etc fields/writeCellCentres:18-19"),
    "graphUniform": ("writeTime", None, "etc graphs/graph.cfg:12")}
CFD0_CRITERIA = [
    dict(id="identity", rule="returned Allrun.dryrun, case manifest fingerprint and raosim_wall_faces.npz equal the "
                             "generated set (sha256)", owner="B1"),
    dict(id="environment", rule="cfd0_status.txt records WM_PROJECT_VERSION=13 (etc/bashrc:36 at the pinned commit)",
         owner="B1 log strings"),
    dict(id="blockMesh", rule="log.blockMesh ends with 'End' and contains no 'FOAM FATAL'", owner="B1 log strings"),
    dict(id="checkMesh", rule="log.checkMesh reports 'Mesh OK.' and no 'Failed N mesh checks.' (checkMesh returns 0 "
                              "either way)", owner="B1 log strings"),
    dict(id="foamRun", rule="log.foamRun contains no 'FOAM FATAL' and ends with 'End'", owner="B1 log strings"),
    dict(id="function_outputs", rule="every declared function object with an expected output path has at least one "
                                      "readable file for every path", owner="B2 reader"),
    dict(id="inlet_face_order", rule="written inlet patch faces (polyMesh and inletSurface VTK) match the manifest "
                                      "inlet-face table in order, orientation and area", owner="B2 reader (polyMesh, VTK)"),
    dict(id="wall_face_table", rule="written wall patch faces (polyMesh and wallSurface VTK) match raosim_wall_faces.npz "
                                     "(order, orientation, S_f)", owner="B2 reader (polyMesh, VTK)"),
    dict(id="inviscid_path", rule="inviscid path recorded if detectable from log.foamRun, else UNVERIFIED (not counted)",
         owner="B1 log strings (no confirmed string at the pinned commit; UNVERIFIED)")]
COUNTED = tuple(c["id"] for c in CFD0_CRITERIA if c["id"] != "inviscid_path")
SURFACE_FIELDS = ("p", "T", "U", "rho")
TIME_TOKENS = ("<startTime>", "<time>", "<writeTime>")
SYNTHETIC_MARK = "synthetic fixture"
VERTEX_REL_ROUNDING = 0.5e-14
STAGE2_EVIDENCE = [dict(
    file="etc/bashrc", lines="36", text="export WM_PROJECT_VERSION=13",
    copy="builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B1/of13_refs_stage2/etc_bashrc",
    sha256="4ea3df05be813f5964bf8acd3555d5ba5c865f0bbec171ca80111dcd1527d794",
    note="fetched in B1 stage 2; supports the Allrun.dryrun environment gate (ENTRY_EVIDENCE keeps its v1 status)")]
INVISCID_NOTE = ("no log string confirmed at the pinned commit: shockFluid.C:148-166 sets inviscid when max(mu) = 0 "
                 "and builds no transport model, with no log line in that block")


# --------------------------------------------------------------------------- log strings (B1-owned)
def check_mesh_result(text):
    ok = re.search(E13.CHECKMESH_OK_ERE, text, re.M) is not None
    failed = re.search(E13.CHECKMESH_FAILED_ERE, text, re.M) is not None
    return "FAILED" if failed else ("OK" if ok else "ABSENT")


def has_fatal(text):
    return E13.FOAM_FATAL in text


def has_end(text):
    return re.search(E13.END_ERE, text, re.M) is not None


def janaf_clamp_count(text):
    return text.count(E13.JANAF_CLAMP)


# --------------------------------------------------------------------------- checker
def _text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _kv(text):
    out = {}
    for ln in (text or "").splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _verdict(ok, **kw):
    return dict(status="PASS" if ok else "FAIL", **kw)


def _fail(reason):
    return dict(status="FAIL", reason=reason)


def _tol(t):
    return dict(area_rel_tol=t["area_rel_tol"], centre_tol_m=t["centre_tol_m"])


def _controls(d):
    txt = _text(os.path.join(d, "system", "controlDict"))
    try:
        ctl = E13.parse_foam(txt) if txt else {}
    except (ValueError, IndexError, KeyError):
        ctl = {}
    start = float(ctl.get("startTime", ["0"])[0]) if ctl else 0.0
    wp = int(ctl.get("writePrecision", ["6"])[0]) if ctl else 6
    return start, wp


def _identity(d, e):
    allrun = os.path.join(d, "Allrun.dryrun")
    a = E13.sha256_file(allrun) if os.path.isfile(allrun) else None
    fp = None
    mtext = _text(os.path.join(d, E13.MANIFEST_NAME))
    if mtext:
        try:
            fp = json.loads(mtext).get("case_fingerprint_sha256")
        except ValueError:
            fp = None
    npz = os.path.join(d, E13.WALL_FACES_NAME)
    n = E13.sha256_file(npz) if os.path.isfile(npz) else None
    chk = dict(allrun_dryrun=a == e["allrun_dryrun_sha256"], case_fingerprint=fp == e["dry_run_case_fingerprint_sha256"],
               wall_faces_npz=n == e["wall_faces_npz_sha256"])
    return _verdict(all(chk.values()), **chk)


def _environment(status):
    v = status.get("WM_PROJECT_VERSION")
    return _verdict(v == "13" and status.get("environment") != "FAIL", WM_PROJECT_VERSION=v,
                    status_file_present=bool(status), evidence="etc/bashrc:36 (OpenFOAM-13@65eda17)")


def _log_criteria(logs):
    out = {}
    for n in ("blockMesh", "foamRun"):
        t = logs[n]
        out[n] = _verdict(t is not None and not has_fatal(t) and has_end(t), log_present=t is not None,
                          fatal=None if t is None else has_fatal(t), end=None if t is None else has_end(t))
    t = logs["checkMesh"]
    res = "ABSENT" if t is None else check_mesh_result(t)
    out["checkMesh"] = _verdict(res == "OK" and not has_fatal(t or ""), log_present=t is not None, result=res,
                                fatal=None if t is None else has_fatal(t))
    return out


def _expand(case_dir, pattern, start_time):
    """Candidate paths for a declared output pattern: time tokens expand to numeric directories (a leading
    <writeTime> to case time directories after startTime), '*' segments glob, literal names are kept."""
    parts = pattern.split("/")
    cur = [Path(case_dir)]
    for k, seg in enumerate(parts):
        last = k == len(parts) - 1
        nxt = []
        for base in cur:
            if seg in TIME_TOKENS:
                dirs = X.list_time_dirs(base)
                if k == 0:
                    dirs = [q for q in dirs if float(q.name) > start_time]
                nxt.extend(dirs)
            elif "*" in seg:
                nxt.extend(sorted(q for q in base.glob(seg) if (q.is_file() if last else q.is_dir())))
            else:
                nxt.append(base / seg)
        cur = nxt
    return cur


def _read_output(path, out_type):
    if ".vtk" in path.name:
        return X.read_vtk_polydata(path, require_fields=SURFACE_FIELDS)
    if out_type.startswith("sets"):
        return X.read_raw_set(path)
    return X.read_vol_field(path)


def _function_outputs(d, e, start_time):
    per, ok_all = {}, True
    for o in e["outputs"]:
        pats = o.get("expected_relative_paths") or []
        if not pats:
            per[o["name"]] = dict(status="NO_FILE_EXPECTED", type=o["type"], evidence=o.get("evidence"))
            continue
        rows = []
        for pat in pats:
            cands = _expand(d, pat, start_time)
            if pat.endswith(".dat"):
                cands = [c for c in cands if c.exists() or c.with_name(c.name + ".gz").exists()]
                reads = [X.read_dat_history(cands)] if cands else []
            else:
                reads = [_read_output(c, o["type"]) for c in cands]
            good = [r for r in reads if r.ok]
            row = dict(pattern=pat, n_candidates=len(cands), n_readable=len(good),
                       reasons=sorted({r.reason for r in reads if not r.ok})[:3],
                       files=[dict(path=os.path.relpath(r.path, d), sha256=r.sha256) for r in good[-2:]])
            if pat.endswith(".dat") and good:
                row["n_rows"] = int(len(good[0].time_s))
            rows.append(row)
        ok = all(r["n_readable"] >= 1 for r in rows)
        ok_all = ok_all and ok
        per[o["name"]] = dict(status="PASS" if ok else "FAIL", type=o["type"], patterns=rows)
    return dict(status="PASS" if ok_all else "FAIL", outputs=per)


def _local(points, faces):
    idx = np.unique(np.concatenate([np.asarray(f) for f in faces]))
    m = {int(v): i for i, v in enumerate(idx)}
    return np.asarray(points)[idx], [np.array([m[int(v)] for v in f], dtype=np.int64) for f in faces]


def _mesh_patch(mesh, patch, res):
    """Geometry-only face set of a polyMesh patch (unit p placeholder) and data-resolution tolerances."""
    faces = [mesh.faces[i] for i in mesh.patch_face_indices(patch)]
    P, F = _local(mesh.points_m, faces)
    C = X.polygon_centres(P, F)
    Sf, flips = X.orient_outward(patch, C, X.polygon_area_vectors(P, F))
    fd = X.FaceData(patch, X.SurfaceIdentity("other", patch=patch, source="constant/polyMesh"), C, Sf, np.ones(len(F)),
                    orientation=f"geometric rule ({patch}); {flips} of {len(F)} flipped")
    tol = X.vtk_tolerances(X.VtkPolyData(X.AVAILABLE, "polyMesh", points_m=P, faces=F, value_rel_resolution=res))
    return fd, dict(tol, resolution_basis="blockMeshDict vertices 15 digits plus polyMesh writePrecision")


def _surface(d, e, name, start_time):
    o = next((o for o in e["outputs"] if o["name"] == name), None)
    if o is None or not o.get("expected_relative_paths"):
        return None, f"{name} not declared"
    for c in reversed(_expand(d, o["expected_relative_paths"][0], start_time)):
        v = X.read_vtk_polydata(c, require_fields=SURFACE_FIELDS)
        if v.ok:
            return v, os.path.relpath(c, d)
    return None, f"{name}: no readable VTK surface"


def _compare_mesh(mesh, patch, res, fn):
    if not mesh.ok:
        return _fail(f"polyMesh: {mesh.reason}")
    try:
        fd, tol = _mesh_patch(mesh, patch, res)
    except (KeyError, ValueError) as exc:
        return _fail(f"polyMesh patch {patch}: {exc}")
    return dict(fn(fd, tol), tolerances=tol)


def _compare_surface(d, e, name, patch, start_time, fn):
    v, where = _surface(d, e, name, start_time)
    if v is None:
        return _fail(where)
    try:
        fd = X.face_data_from_vtk(v, patch, X.SurfaceIdentity("other", patch=patch, source=where))
    except ValueError as exc:
        return _fail(f"{where}: {exc}")
    tol = X.vtk_tolerances(v)
    return dict(fn(fd, tol), file=where, tolerances=tol)


def _inlet_order(d, e, mesh, res, start_time):
    tab = e["inlet_faces"]
    C = np.asarray(tab["centre_m"], float)
    Sf = np.asarray(tab.get("Sf_m2") or [[s, 0.0, 0.0] for s in tab["Sf_x_m2"]], float)

    def cmp_(fd, tol):
        return X.compare_face_table(fd, Sf, C, **_tol(tol))
    out = dict(polyMesh=_compare_mesh(mesh, "inlet", res, cmp_),
               surface=_compare_surface(d, e, "inletSurface", "inlet", start_time, cmp_))
    return _verdict(all(v["status"] == "PASS" for v in out.values()), **out)


def _wall_table(d, e, mesh, res, start_time):
    table = X.read_wall_face_table(os.path.join(d, E13.WALL_FACES_NAME))
    if table.get("status") != X.AVAILABLE:
        return _fail(f"wall-face table: {table.get('reason')}")
    sha_ok = table["sha256"] == e["wall_faces_npz_sha256"]
    h = float(e["half_angle_rad"])

    def cmp_(fd, tol):
        return X.compare_wall_faces(fd, table, **_tol(tol), half_angle_rad=h)
    out = dict(polyMesh=_compare_mesh(mesh, "wall", res, cmp_),
               surface=_compare_surface(d, e, "wallSurface", "wall", start_time, cmp_))
    ok = sha_ok and all(v["status"] == "PASS" for v in out.values())
    return _verdict(ok, table=dict(sha256=table["sha256"], matches_manifest=sha_ok, n_faces=int(len(table["Sf_m2"]))),
                    **out)


def _check_entry(root, e):
    d = os.path.join(root, *e["dir"].split("/"))
    rec = dict(dir=e["dir"], case_id=e["case_id"], family=e["family"], variant=e["variant"], present=os.path.isdir(d))
    if not rec["present"]:
        crit = {c: _fail("case directory missing from the returned tree") for c in COUNTED}
        crit["inviscid_path"] = dict(status="UNVERIFIED", reason=INVISCID_NOTE)
        return dict(rec, status="FAIL", criteria=crit, synthetic=False)
    logs = {n: _text(os.path.join(d, f"log.{n}")) for n in ("blockMesh", "checkMesh", "foamRun")}
    status = _kv(_text(os.path.join(d, STATUS_NAME)))
    start_time, wp = _controls(d)
    res = VERTEX_REL_ROUNDING + 0.5 * 10.0 ** (1 - wp)
    mesh = X.read_poly_mesh(os.path.join(d, "constant", "polyMesh"))
    crit = dict(identity=_identity(d, e), environment=_environment(status))
    crit.update(_log_criteria(logs))
    crit["function_outputs"] = _function_outputs(d, e, start_time)
    crit["inlet_face_order"] = _inlet_order(d, e, mesh, res, start_time)
    crit["wall_face_table"] = _wall_table(d, e, mesh, res, start_time)
    crit["inviscid_path"] = dict(status="UNVERIFIED", reason=INVISCID_NOTE)
    diag = dict(status_file=status, polyMesh=dict(status=mesh.status, reason=mesh.reason, n_cells=mesh.n_cells,
                                                  patches=[(b["name"], b["type"], b["nFaces"]) for b in mesh.boundary]),
                start_time=start_time, write_precision=wp)
    if e.get("gas_model") == "nasa7_frozen" and logs["foamRun"] is not None:
        diag["janaf_out_of_range_warnings"] = janaf_clamp_count(logs["foamRun"])
    bnd = _text(os.path.join(d, "constant", "polyMesh", "boundary")) or ""
    synthetic = any(SYNTHETIC_MARK in t for t in list(logs.values()) + [bnd] if t)
    ok = all(crit[c]["status"] == "PASS" for c in COUNTED)
    return dict(rec, status="PASS" if ok else "FAIL", criteria=crit, diagnostics=diag, synthetic=synthetic)


def check_cfd0_return(return_dir, manifest_path=None, result_path=None):
    """CFD0 result checker.  Scores every dry-run copy of the manifest in the returned tree; the CFD0 status is PASS
    iff every main copy passes every counted criterion (probe copies are scored separately and do not fail it).
    Writes cfd0_result.json (default: into return_dir) and returns it."""
    root = os.path.abspath(return_dir)
    if manifest_path is None:
        cand = os.path.join(root, MANIFEST_NAME)
        manifest_path = cand if os.path.isfile(cand) else os.path.join(OUT_DEFAULT, MANIFEST_NAME)
    with open(manifest_path) as f:
        man = json.load(f)
    entries = [_check_entry(root, e) for e in man["entries"]]
    main = [r for r in entries if r["variant"] == "case"]
    probe = [r for r in entries if r["variant"] == "probe"]
    ok = bool(main) and all(r["status"] == "PASS" for r in main)
    synthetic = any(r["synthetic"] for r in entries)
    failed = {r["dir"]: [c for c in COUNTED if r["criteria"][c]["status"] != "PASS"] for r in entries
              if r["status"] != "PASS"}
    result = dict(
        schema=CHECK_SCHEMA, status="PASS" if ok else "FAIL",
        probe_status="PASS" if probe and all(r["status"] == "PASS" for r in probe) else "FAIL",
        status_by_case={r["case_id"]: r["status"] for r in main}, failed_criteria=failed,
        evidence_class="infrastructure (runtime compatibility; no flow claim)",
        input_kind="synthetic fixture (checker self-test; not runtime evidence)" if synthetic else "returned tree",
        synthetic_fixture_detected=synthetic,
        runtime_compatibility=(E13.RUNTIME_STATUS if synthetic else
                               f"CFD0 dry run scored {'PASS' if ok else 'FAIL'} from the user's returned logs"),
        criteria=CFD0_CRITERIA, counted=list(COUNTED), families_covered=man.get("families_covered"),
        unavailable_families=man.get("unavailable_families"), entries=entries,
        manifest=dict(path=os.path.relpath(os.path.abspath(manifest_path), ROOT), sha256=E13.sha256_file(manifest_path)),
        reader_module=dict(path=FAM._rel(X.__file__), sha256=E13.sha256_file(X.__file__), accepted="verify_opus_b_B2_B2_r0"),
        checker_script=dict(path=FAM._rel(__file__), sha256=E13.sha256_file(__file__)),
        log_strings=dict(checkmesh_ok=E13.CHECKMESH_OK_ERE, checkmesh_failed=E13.CHECKMESH_FAILED_ERE, end=E13.END_ERE,
                         fatal=E13.FOAM_FATAL, janaf_clamp=E13.JANAF_CLAMP),
        processes_spawned=0)
    path = result_path or os.path.join(root, RESULT_NAME)
    with open(path, "w") as f:
        json.dump(E13.py(result), f, indent=1, allow_nan=False)
    return result


# --------------------------------------------------------------------------- dry-run copies
def render_allrun_dryrun(case_id, variant):
    return f"""#!/bin/sh
# CFD0 dry run of {case_id} ({variant} copy): blockMesh, checkMesh and about {N_STEPS} fixed-deltaT foamRun steps.
# Logs and cfd0_status.txt stay in this directory.  Runs to the end unless blockMesh fails.
cd "$(dirname "$0")" || exit 1
status=cfd0_status.txt
: > "$status"
echo "case_id={case_id}" >> "$status"
echo "variant={variant}" >> "$status"
echo "WM_PROJECT_VERSION=${{WM_PROJECT_VERSION:-unset}}" >> "$status"
if [ "${{WM_PROJECT_VERSION:-}}" != "13" ]; then
    echo "environment=FAIL" >> "$status"
    exit 2
fi
rm -f log.blockMesh log.checkMesh log.foamRun
blockMesh > log.blockMesh 2>&1
echo "blockMesh_exit=$?" >> "$status"
if grep -Eq '{E13.END_ERE}' log.blockMesh && ! grep -q '{E13.FOAM_FATAL}' log.blockMesh; then
    echo "blockMesh_clean=yes" >> "$status"
else
    echo "blockMesh_clean=no" >> "$status"
    exit 3
fi
checkMesh -allTopology -allGeometry > log.checkMesh 2>&1
echo "checkMesh_exit=$?" >> "$status"
if grep -Eq '{E13.CHECKMESH_OK_ERE}' log.checkMesh && ! grep -Eq '{E13.CHECKMESH_FAILED_ERE}' log.checkMesh; then
    echo "checkMesh_result=OK" >> "$status"
else
    echo "checkMesh_result=FAILED" >> "$status"
fi
foamRun > log.foamRun 2>&1
echo "foamRun_exit=$?" >> "$status"
if grep -q '{E13.FOAM_FATAL}' log.foamRun; then
    echo "foamRun_fatal=yes" >> "$status"
else
    echo "foamRun_fatal=no" >> "$status"
fi
exit 0
"""


def render_run_all(dirs):
    lines = "\n".join(f"    {d} \\" for d in dirs)
    return f"""#!/bin/sh
# CFD0 dry run (rev2 B1): runs every Allrun.dryrun listed below, then packs logs and outputs for return.
cd "$(dirname "$0")" || exit 1
summary=cfd0_run_summary.txt
: > "$summary"
echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$summary"
echo "WM_PROJECT_VERSION=${{WM_PROJECT_VERSION:-unset}}" >> "$summary"
for d in \\
{lines}
    ; do
    sh "$d/Allrun.dryrun"
    echo "$d exit=$?" >> "$summary"
done
tar -czf cfd0_return.tar.gz "$summary" {" ".join(dirs)}
echo "Return cfd0_return.tar.gz (logs, cfd0_status.txt, postProcessing, constant/polyMesh, time directories)."
"""


def forced_write_analysis(files, n_steps=N_STEPS):
    """Per function object: its write control in the dry-run copy and whether it writes within n_steps."""
    ctl = E13.parse_foam(files["system/controlDict"])
    every = int(ctl["writeInterval"][0]) if ctl["writeControl"][0] == "timeStep" else None
    out = {}
    for fo in E13.function_objects(E13.parse_foam(files["system/functions"])):
        if fo["kind"] == "includeFunc":
            c, iv, ev = TEMPLATE_DEFAULT_CONTROLS[fo["template"]]
        else:
            c = fo["dict"].get("writeControl", ["timeStep"])[0]
            iv = int(fo["dict"].get("writeInterval", ["1"])[0]) if c == "timeStep" else None
            ev = "explicit dictionary"
        if c == "timeStep":
            ok = iv is not None and 1 <= iv <= n_steps
        elif c == "writeTime":
            ok = every is not None and 1 <= every <= n_steps
        else:
            ok = False
        out[fo["name"]] = dict(type=fo["template"], write_control=c, write_interval=iv, writes_within_steps=bool(ok),
                               evidence=ev)
    return out


def l1_plans(ctx):
    plans, unavailable = FAM.family_plans(ctx)
    return [p for p in plans if p["lv"]["case_suffix"] == "L1"], unavailable


def build_dry_run_set(out, ctx, determinism=True):
    """Write the dry-run copies for every family's L1 case into out; returns the dry-run manifest."""
    plans, unavailable = l1_plans(ctx)
    walls, entries, dirs = {}, [], []
    for pl in plans:
        prod = FAM.build_case(pl, walls, "production")[1]
        for variant, mode in (("case", "dryrun"), ("probe", "dryrun_probe")):
            files, man, mesh = FAM.build_case(pl, walls, mode)
            files["Allrun.dryrun"] = render_allrun_dryrun(pl["case_id"], variant)
            det = None
            if determinism:
                files2, _, mesh2 = FAM.build_case(pl, walls, mode)
                files2["Allrun.dryrun"] = render_allrun_dryrun(pl["case_id"], variant)
                det = files == files2 and mesh["wall_faces_npz"] == mesh2["wall_faces_npz"]
            rel = f"{pl['case_id']}/{variant}"
            E13.write_case(files, os.path.join(out, *rel.split("/")), {E13.WALL_FACES_NAME: mesh["wall_faces_npz"]})
            C, Sf = E13.end_faces(mesh["X"], mesh["R"], mesh["nr"], mesh["half"], "inlet")
            ctl = man["run_controls"]["dry_run"]
            inflow = man["inflow"]
            entries.append(dict(
                dir=rel, case_id=pl["case_id"], family=pl["family"], variant=variant, run_mode=mode,
                production_case_fingerprint_sha256=prod["case_fingerprint_sha256"],
                dry_run_case_fingerprint_sha256=man["case_fingerprint_sha256"],
                allrun_dryrun_sha256=E13.sha256_bytes(files["Allrun.dryrun"].encode()),
                wall_faces_npz_sha256=man["geometry"]["wall_faces_npz_sha256"],
                n_wall_faces=man["geometry"]["closed_surface_check"]["n_wall_faces"],
                half_angle_rad=man["geometry"]["half_angle_rad"], wedge_total_deg=man["geometry"]["wedge_total_deg"],
                n_inlet_faces=int(mesh["nr"]), inlet_faces=dict(order="j = 0..nr-1 (axis to wall)",
                                                                centre_m=C.tolist(), Sf_x_m2=Sf[:, 0].tolist(),
                                                                Sf_m2=Sf.tolist()),
                n_steps=ctl["n_steps"], delta_t_s=ctl["delta_t_s"], write_every_steps=ctl["write_every_steps"],
                outputs=man["outputs"], forced_writes=forced_write_analysis(files),
                static_checks_all_pass=man["static_checks"]["all_pass"], deterministic=det,
                inflow_mode=inflow["mode"], inflow_file=inflow.get("inflow_file"),
                inflow_file_sha256=inflow.get("inflow_file_sha256"), inflow_synthetic=inflow.get("synthetic"),
                gas_model=man["gas"]["model"]))
            dirs.append(rel)
    script = render_run_all(dirs)
    with open(os.path.join(out, "run_cfd0_dry_run.sh"), "w", newline="\n") as f:
        f.write(script)
    os.chmod(os.path.join(out, "run_cfd0_dry_run.sh"), 0o755)
    unverified = [dict(file=f, entry=e, evidence=r) for f, e, s, r in E13.ENTRY_EVIDENCE if s == "UNVERIFIED"]
    man = dict(
        schema="raosim.moc_ext.cfd0_dry_run.v1", template_version=E13.TEMPLATE_VERSION,
        runtime_compatibility=E13.RUNTIME_STATUS, solver_executed=False, checker_status=CHECKER_STATUS,
        checker=dict(entry="moc_ext_cfd0_dry_run.check_cfd0_return",
                     cli=".venv-jax/bin/python tests/experiments/nozzle/moc_ext_cfd0_dry_run.py --check <extracted "
                         "return dir>", result_file=RESULT_NAME,
                     reader_module=dict(path=FAM._rel(X.__file__), sha256=E13.sha256_file(X.__file__))),
        user_instructions=["source OpenFOAM Foundation v13 (WM_PROJECT_VERSION 13)", "sh run_cfd0_dry_run.sh",
                           "return cfd0_return.tar.gz"],
        families_covered=sorted({e["family"] for e in entries}), unavailable_families=unavailable,
        criteria=CFD0_CRITERIA,
        log_strings=dict(checkmesh_ok=E13.CHECKMESH_OK_ERE, checkmesh_failed=E13.CHECKMESH_FAILED_ERE, end=E13.END_ERE,
                         fatal=E13.FOAM_FATAL, janaf_clamp=E13.JANAF_CLAMP,
                         evidence="checkMesh.C:303-311, 334-342, 346, 348; error.C:245; IOerror.C:321; blockMesh.C:403; "
                                  "foamRun.C:200; janafThermoI.H:117-120 (OpenFOAM-13@65eda17)"),
        unverified_checklist=unverified + [dict(file="(checker)", entry="inviscid path in log.foamRun",
                                                evidence=INVISCID_NOTE)],
        stage2_evidence=STAGE2_EVIDENCE, entries=entries,
        run_script=dict(file="run_cfd0_dry_run.sh", sha256=E13.sha256_bytes(script.encode())),
        notes=["A copy whose checkMesh fails still runs foamRun so that function-object behaviour is recorded; the "
               "checker scores it FAIL.",
               "Template v2: the pEx chain (uniform ex, multiply, wallFxProbe) and the monitors are in every copy; "
               "the probe copy no longer differs in its function objects. A probe failure does not fail the main "
               "copy."])
    with open(os.path.join(out, MANIFEST_NAME), "w") as f:
        json.dump(E13.py(man), f, indent=1, allow_nan=False)
    return man


def _alarm(sig, frame):
    raise TimeoutError("hard in-process time limit reached")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--nozzleB-plane", default="auto",
                    help="auto (R2-D6 L* file if D6 Nozzle-B PASS, else synthetic), synthetic, or a file path")
    ap.add_argument("--nasa7-json", default=None, help="NASA-7 set (default: the manufactured probe set)")
    ap.add_argument("--check", default=None, metavar="RETURN_DIR", help="score a returned dry-run tree")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--result", default=None)
    ap.add_argument("--time-limit-s", type=int, default=1200)
    ap.add_argument("--overwrite-default", action="store_true")
    ap.add_argument("--inputs", default=None, help="generated-inputs directory (default: <out>/../inputs)")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(args.time_limit_s)
    t0 = time.time()
    if args.check:
        res = check_cfd0_return(args.check, args.manifest, args.result)
        signal.alarm(0)
        print(json.dumps(dict(status=res["status"], probe_status=res["probe_status"], failed=res["failed_criteria"],
                              input_kind=res["input_kind"], wall_time_s=round(time.time() - t0, 1))))
        return 0 if res["status"] == "PASS" else 2
    out = os.path.abspath(args.out)
    FAM.guard_out(out, OUT_DEFAULT, args.overwrite_default)
    inputs = FAM.resolve_inputs_dir(out, args.inputs, args.overwrite_default)
    FAM.clear_out(out)
    src = E13.load_source("refined")
    p = dict(E13.DEFAULTS, gamma=src["gamma"])
    plane, plane_info = FAM.resolve_nozzleB_plane(args.nozzleB_plane, src, p, inputs=inputs)
    if args.nasa7_json:
        n7 = FAM.load_nasa7(args.nasa7_json)
    else:
        path = os.path.join(inputs, "nasa7_manufactured_probe.json")
        FAM.write_nasa7(path, FAM.manufactured_nasa7_set())
        n7 = FAM.load_nasa7(path)
    ctx = dict(nozzleB_src=src, p=p, base=FAM.BASE_LEVEL, nozzleB_plane=plane, top_plane=FAM.find_plane_file("top"),
               inputs=inputs,
               nasa7=n7, include_l4_matched=False, kl_sensitivities=False, top_plane_search_dir=FAM.B3_D6_DIR,
               top_d6_status=FAM.d6_status(FAM.d6_result(), "top"))
    man = build_dry_run_set(out, ctx)
    ok = all(e["static_checks_all_pass"] and e["deterministic"] and all(v["writes_within_steps"]
                                                                          for v in e["forced_writes"].values())
             for e in man["entries"])
    result = dict(schema="raosim.moc_ext.cfd0_dry_run.result.v1", status="PASS" if ok else "FAIL",
                  evidence_class="verification of generated files only", runtime_compatibility=E13.RUNTIME_STATUS,
                  n_dirs=len(man["entries"]), families_covered=man["families_covered"],
                  inputs=dict(nozzleB_plane=dict(path=plane["path"], sha256=plane["sha256"],
                                                 npz_sha256=plane.get("npz_sha256"), level=plane.get("level"),
                                                 synthetic=bool(plane.get("synthetic"))),
                              nozzleB_matched_real_data=plane_info,
                              nasa7=dict(path=n7["path"], sha256=n7["sha256"], basis=n7["basis"])),
                  checker_status=CHECKER_STATUS,
                  manifest_sha256=E13.sha256_file(os.path.join(out, MANIFEST_NAME)), git_head=E13.git_head_noproc(),
                  script_sha256={FAM._rel(__file__): E13.sha256_file(__file__)}, wall_time_s=time.time() - t0,
                  processes_spawned=0)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(E13.py(result), f, indent=1)
    signal.alarm(0)
    print(json.dumps(dict(status=result["status"], n_dirs=result["n_dirs"], families=result["families_covered"],
                          plane=plane["path"], wall_time_s=round(result["wall_time_s"], 1))))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
