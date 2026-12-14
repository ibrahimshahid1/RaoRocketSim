"""Unit tests of the parity harness itself (compare.py, make_goldens.py helpers).

Fast and golden-free: synthetic golden directories in tmp, a fake STEP
measurer (no CadQuery), tiny PNGs written with Pillow.  These run in the
default suite (no ``parity`` marker) so a broken harness is caught on CI;
the golden-backed tests are in ``test_parity.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.service.parity import compare as cmp
from tests.service.parity import make_goldens as mg
from tests.service.parity.compare import (
    ArtifactKey,
    artifact_keys,
    classify_path,
    derive_outcome,
    diff_values,
    normalise_message,
)

# --------------------------------------------------------------------------- #
# Helpers                                                                       #
# --------------------------------------------------------------------------- #


def fake_step(path: Path) -> dict[str, Any]:
    """Fake STEP measurer: the file holds ``volume=<float>`` (or ``broken``)."""

    text = path.read_text()
    if text.startswith("broken"):
        return {"valid": False, "error": "ValueError: STEP File could not be loaded"}
    return {"valid": True, "n_solids": 1, "volume": float(text.split("=", 1)[1].split()[0])}


def write_png(path: Path, size: tuple[int, int] = (8, 6), blank: bool = False) -> None:
    from PIL import Image

    image = Image.new("RGB", size, (255, 255, 255))
    if not blank:
        image.putpixel((1, 1), (0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


SUMMARY = {
    "backend": "jax", "Rt": 0.0123456789, "epsilon": 10.0, "gamma": 1.24,
    "run_defaults": {"applied": True}, "cooling": {"q_max": 1.5e7, "ok": True},
    "injector": {"atomization": {"smd": float("nan")}, "feasible": True},
    "injector_package": {"dir": "<filled per side>"},
}


def make_golden(root: Path, *, outcome: dict[str, Any], summary: dict[str, Any] | None = SUMMARY,
                files: dict[str, str] | None = None, pngs: dict[str, dict[str, Any]] | None = None,
                out_given: str | None = None) -> Path:
    """A golden-shaped directory: golden.json + out/ (inventory measured with fake_step)."""

    out = root / "out"
    out.mkdir(parents=True)
    given = out_given or str(out)
    if summary is not None:
        doc = json.loads(json.dumps(summary))
        if "injector_package" in doc:
            doc["injector_package"] = {"dir": f"{out}/pintle", "files": {"csv": f"{given}/pintle/x.csv"}}
        (out / "summary.json").write_text(json.dumps(doc, indent=2))
    defaults = {
        "contour.csv": "x,r\n0,1\n1,2\n",
        "pump.json": json.dumps({"rpm": 1.0e5, "ok": True, "path": f"{given}/pump"}),
        "wall.step": "volume=1000.0",
        "wall.stl": "solid wall",
        "pintle/pintle_tip.step": "volume=12.5",
    }
    for rel, text in {**defaults, **(files or {})}.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text)
    for rel, spec in {"profile.png": {}, **(pngs or {})}.items():
        write_png(out / rel, **spec)
    inv = cmp.inventory(out, step_checker=fake_step)
    golden = {
        "schema": cmp.GOLDEN_SCHEMA, "baseline_sha": "391385c", "case": {"name": root.name},
        "repo_root": str(cmp.REPO_ROOT), "out_dir": {"given": given, "absolute": str(out)},
        "outcome": outcome, "inventory": inv,
    }
    (root / cmp.GOLDEN_FILENAME).write_text(json.dumps(golden, indent=2))
    return root


SUCCESS = {"kind": "success", "exit_code": 0, "failed_stage": None, "failed_stages": [], "message": None}


def failure(stage: str, message: str) -> dict[str, Any]:
    return {"kind": "failure", "exit_code": 2, "failed_stage": stage, "failed_stages": [stage],
            "message": message}


def gating(report: cmp.ParityReport) -> set[str]:
    return {d.check for d in report.differences}


# --------------------------------------------------------------------------- #
# Artifact keys                                                                 #
# --------------------------------------------------------------------------- #


def test_classify_path_uses_the_service_rule_table():
    assert classify_path("summary.json") == ArtifactKey("report", None, None, "json")
    assert classify_path("contour.csv") == ArtifactKey("table", "nozzle", None, "csv")
    assert classify_path("regen.stl") == ArtifactKey("mesh", "regen", "regen", "stl")
    assert classify_path("pump/pump_parts/fuel_impeller.stl") == ArtifactKey(
        "mesh", "pump.fuel", "fuel_impeller", "stl")
    assert classify_path("pintle/pintle_tip.step") == ArtifactKey("cad.part", "injector", "pintle_tip", "step")
    assert classify_path("odd/thing.STP").format == "step"
    assert classify_path("weird.xyz").role == "other"


def test_artifact_keys_demote_an_stl_with_a_step_sibling_to_mesh():
    keys = artifact_keys(["wall.step", "wall.stl", "jacket.stl", "pintle/a.step", "pintle/pintle_parts/a.stl"])
    assert keys["wall.step"].role == "cad.part"
    assert keys["wall.stl"] == ArtifactKey("mesh", "regen", "wall", "stl")
    assert keys["jacket.stl"].role == "cad.part"           # no STEP: the only exported solid
    assert keys["pintle/pintle_parts/a.stl"].role == "cad.part"  # different directory


def test_artifact_keys_give_a_sidecar_its_subjects_component():
    keys = artifact_keys(["wall.step", "wall.cad.json", "orphan.cad.json"])
    assert keys["wall.cad.json"] == ArtifactKey("report", "regen", "wall", "json")
    assert keys["orphan.cad.json"] == ArtifactKey("report", None, "orphan", "json")


def test_parity_cases_are_the_four_reference_argfiles():
    on_disk = sorted(p.relative_to(cmp.REPO_ROOT).as_posix()
                     for p in (cmp.REPO_ROOT / "examples" / "cli").glob("*.args"))
    assert sorted(case.argfile for case in cmp.PARITY_CASES) == on_disk
    assert {case.name for case in cmp.PARITY_CASES if case.expect == "failure"} == {
        "test_13kn_movable_pintle", "test_13kn_sealevel_regen_allstl"}


def test_runner_command_is_the_plain_legacy_cli():
    case = cmp.CASES_BY_NAME["test_13kn_movable_pintle"]
    out = mg.out_argument(cmp.golden_dir(case.name, root=cmp.REPO_ROOT / "builds" / "_goldens") / "out")
    assert out == "builds/_goldens/391385c/test_13kn_movable_pintle/out"
    assert mg.runner_command(case, out, python="py") == [
        "py", "-m", "lrekit", "@examples/cli/test_13kn_movable_pintle.args", "--out", out]
    assert set(mg.RUNNER_ENV) == {"PYTHONUNBUFFERED", "NO_COLOR", "MPLBACKEND"}


# --------------------------------------------------------------------------- #
# Outcome derivation                                                            #
# --------------------------------------------------------------------------- #


def test_derive_outcome_success_walks_banners_forward_only():
    pairs = [("stdout", "▸ Build plan\n"), ("stdout", "▸ Performance\n"),
             ("stdout", "▸ Constructing contour (bezier)\n"), ("stdout", "▸ Sizing wall + channels\n"),
             ("stdout", "▸ Constructing contour again\n"),   # backwards: ignored
             ("stdout", "▸ Done  →  out/\n")]
    outcome = derive_outcome(pairs, exit_code=0, summary={"wall_geometry": {}})
    assert outcome["kind"] == "success"
    assert outcome["stages_seen"] == ["S02.resolve", "S04.performance", "S05.contour",
                                      "S07.wall_sizing", "S14.summary"]
    assert outcome["failed_stage"] is None and outcome["message"] is None


def test_derive_outcome_handled_failure_uses_the_hint_and_the_gate_line():
    pairs = [("stdout", "▸ Performance\n"), ("stdout", "▸ Constructing contour\n"),
             ("stderr", "some warning\n"),
             ("stdout", "  contour failed the export gate: eps 4.524 outside chart\n")]
    outcome = derive_outcome(pairs, exit_code=2, summary=None)
    assert outcome["kind"] == "failure"
    assert outcome["hint_stage"] == outcome["failed_stage"] == "S05.contour"
    assert outcome["message"] == "contour failed the export gate: eps 4.524 outside chart"


def test_derive_outcome_argparse_error_names_prog_and_normalises():
    pairs = [("stderr", "usage: __main__.py [-h] ...\n"),
             ("stderr", "__main__.py: error: --gamma cannot override the propellant table\n")]
    outcome = derive_outcome(pairs, exit_code=2, summary=None)
    assert outcome["failed_stage"] == "S03.thermo"
    assert normalise_message(outcome["message"]) == "error: --gamma cannot override the propellant table"
    assert normalise_message("lrekit: error: --gamma cannot override the propellant table") == \
        normalise_message(outcome["message"])


def test_derive_outcome_reads_an_escaped_exception_from_the_traceback():
    pairs = [("stdout", "▸ Regen geometry\n"), ("stderr", "Traceback (most recent call last):\n"),
             ("stderr", '  File "x.py", line 1, in <module>\n'),
             ("stderr", "lrekit.assembly.cad.AssemblyError: requested engine assembly failed a "
                        "required placement/export gate\n")]
    outcome = derive_outcome(pairs, exit_code=1, summary=None)
    assert outcome["kind"] == "failure"
    assert outcome["failed_stage"] == "S11.assembly"
    assert normalise_message(outcome["message"]).startswith("AssemblyError: requested engine assembly")


def test_derive_outcome_falls_back_to_summary_markers_then_last_stage():
    summary = {"pump_package": {"status": "failed", "error": "KeyError: 'valid'"}}
    pairs = [("stdout", "▸ Electric pump\n"), ("stdout", "▸ Injector interface\n"), ("stdout", "bye\n")]
    outcome = derive_outcome(pairs, exit_code=2, summary=summary)
    assert outcome["failed_stage"] == "S09.pump"
    assert outcome["failed_stages"] == ["S09.pump"]
    no_marker = derive_outcome(pairs, exit_code=2, summary=None)
    assert no_marker["failed_stage"] == "S10.interface"
    assert no_marker["message"] == "bye"


def test_normalise_message_tokenises_paths():
    tokens = cmp._tokens(["/x/runs/r1/out", "builds/g/out"], ["/repo"])
    assert normalise_message("\x1b[31mwrote /x/runs/r1/out/a.step\x1b[0m", tokens) == "wrote <OUT>/a.step"
    assert normalise_message("see builds/g/out/b and /repo/src", tokens) == "see <OUT>/b and <REPO>/src"


# --------------------------------------------------------------------------- #
# Value comparison                                                              #
# --------------------------------------------------------------------------- #


def test_diff_values_rules():
    assert diff_values({"a": float("nan")}, {"a": float("nan")}, rel_tol=1e-9) == []
    assert diff_values(1.0, 1.0 + 1e-12, rel_tol=1e-9) == []
    assert diff_values(1.0, 1.0 + 1e-6, rel_tol=1e-9) == [("", 1.0, 1.0 + 1e-6)]
    assert diff_values(1.0, 1.0 + 1e-12, rel_tol=None) != []          # exact JSON
    assert diff_values(True, 1, rel_tol=1e-9) != []                   # bool is not a number
    assert diff_values(3, 3.0, rel_tol=None) == []
    assert diff_values(math.inf, math.inf, rel_tol=1e-9) == []
    assert diff_values({"a": 1}, {"b": 1}, rel_tol=None) == [("/a", 1, "<missing>"), ("/b", "<missing>", 1)]
    assert diff_values([1, 2], [1], rel_tol=None) == [("#len", 2, 1)]
    assert diff_values({"p": "/g/out/x"}, {"p": "/r/out/x"}, rel_tol=None,
                       tokens_golden=[("/g/out", "<OUT>")], tokens_actual=[("/r/out", "<OUT>")]) == []
    assert diff_values({"a": {"t": 1.0}}, {"a": {"t": 2.0}}, rel_tol=1e-9,
                       overrides={"/a/t": (None, "volatile")}) == []
    assert diff_values({"a": {"t": 1.0}}, {"a": {"t": 1.05}}, rel_tol=1e-9,
                       overrides={"/a": (0.1, "loose")}) == []


# --------------------------------------------------------------------------- #
# Measurements                                                                  #
# --------------------------------------------------------------------------- #


def test_png_check_size_and_blankness(tmp_path):
    write_png(tmp_path / "a.png", (20, 10))
    write_png(tmp_path / "b.png", (5, 5), blank=True)
    (tmp_path / "c.png").write_bytes(b"not a png")
    assert cmp.png_check(tmp_path / "a.png") | {"mode": None} == {
        "width": 20, "height": 10, "nonblank": True, "mode": None}
    assert cmp.png_check(tmp_path / "b.png")["nonblank"] is False
    assert cmp.png_check(tmp_path / "c.png")["nonblank"] is None


def test_inventory_reuses_measurements_of_identical_bytes(tmp_path):
    (tmp_path / "a.step").write_text("volume=1.0")
    calls: list[Path] = []

    def counting(path: Path) -> dict[str, Any]:
        calls.append(path)
        return fake_step(path)

    first = cmp.inventory(tmp_path, step_checker=counting)
    second = cmp.inventory(tmp_path, step_checker=counting, reuse={e["path"]: e for e in first})
    assert len(calls) == 1 and first == second
    assert first[0]["role"] == "cad.part" and first[0]["step"]["volume"] == 1.0


# --------------------------------------------------------------------------- #
# compare() end to end                                                          #
# --------------------------------------------------------------------------- #


def test_compare_self_and_moved_out_dir_pass(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS, out_given="builds/_goldens/391385c/g/out")
    assert cmp.compare(golden, golden, step_checker=fake_step).ok
    rerun = make_golden(tmp_path / "elsewhere" / "rerun", outcome=SUCCESS)  # other out path everywhere
    report = cmp.compare(golden, rerun, step_checker=fake_step)
    assert report.ok, report.format()
    assert report.checked["summary_keys"] == len(SUMMARY)
    assert report.checked["step"] == 2 and report.checked["png"] == 1


def test_compare_detects_each_kind_of_difference(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    summary = json.loads(json.dumps(SUMMARY))
    summary["cooling"]["q_max"] *= 1 + 1e-6
    summary["cooling"]["ok"] = False
    run = make_golden(
        tmp_path / "r", outcome=SUCCESS, summary=summary,
        files={"contour.csv": "x,r\n0,1\n1,3\n", "pump.json": json.dumps({"rpm": 1.0e5, "ok": False}),
               "wall.step": "volume=1000.01", "pintle/pintle_tip.step": "broken", "extra.csv": "a\n"},
        pngs={"profile.png": {"size": (9, 6)}})
    report = cmp.compare(golden, run, step_checker=fake_step)
    assert not report.ok
    assert gating(report) == {"summary", "csv", "json", "step", "png", "artifacts"}
    keys = {d.key for d in report.differences}
    assert "S07.cooling:/cooling/q_max" in keys and "S07.cooling:/cooling/ok" in keys
    assert "contour.csv:3" in keys
    assert "wall.step#volume" in keys and "pintle/pintle_tip.step#valid" in keys
    assert "profile.png#size" in keys
    assert "(table, -, -, csv)" in keys     # extra.csv changes the multiset


def test_compare_step_volume_within_tolerance_passes(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    run = make_golden(tmp_path / "r", outcome=SUCCESS, files={"wall.step": "volume=1000.0000001"})
    assert cmp.compare(golden, run, step_checker=fake_step).ok


def test_compare_blank_png_fails(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    run = make_golden(tmp_path / "r", outcome=SUCCESS, pngs={"profile.png": {"blank": True}})
    report = cmp.compare(golden, run, step_checker=fake_step)
    assert {d.key for d in report.differences} == {"profile.png#nonblank"}


def test_compare_summary_tolerance_override_needs_no_code_change(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    summary = json.loads(json.dumps(SUMMARY))
    summary["cooling"]["q_max"] *= 1 + 1e-6
    run = make_golden(tmp_path / "r", outcome=SUCCESS, summary=summary)
    report = cmp.compare(golden, run, step_checker=fake_step,
                         summary_overrides={"/cooling/q_max": (1e-5, "test: recorded reason")})
    assert report.ok, report.format()


def test_failure_golden_gates_on_stage_and_message_only(tmp_path):
    message = "__main__.py: error: nozzle expansion rejected: eps 4.524 below chart (builds/x/out)"
    golden = make_golden(tmp_path / "g", outcome=failure("S03.thermo", message), summary=None,
                         out_given="builds/x/out")
    run_message = f"lrekit: error: nozzle expansion rejected: eps 4.524 below chart ({tmp_path}/r/out)"
    same = make_golden(tmp_path / "r", outcome=failure("S03.thermo", run_message), summary=None,
                       files={"extra.csv": "a\n"})
    report = cmp.compare(golden, same, step_checker=fake_step)
    assert report.ok, report.format()
    assert any("non-gating" in note for note in report.notes)     # the extra file is a note
    stage_message = run_message.replace(f"{tmp_path}/r/out", f"{tmp_path}/s/out")
    other_stage = make_golden(tmp_path / "s", outcome=failure("S05.contour", stage_message), summary=None)
    assert {d.key for d in cmp.compare(golden, other_stage, step_checker=fake_step).differences} == {
        "failed_stage"}
    other_text = make_golden(tmp_path / "t", outcome=failure("S03.thermo", "error: something else"),
                             summary=None)
    assert {d.key for d in cmp.compare(golden, other_text, step_checker=fake_step).differences} == {
        "message"}
    succeeded = make_golden(tmp_path / "u", outcome=SUCCESS, summary=None)
    assert {d.key for d in cmp.compare(golden, succeeded, step_checker=fake_step).differences} == {"kind"}


def _service_run(root: Path, golden: Path, *, run_status: str, stages: list[dict[str, Any]],
                 error: str | None = None, with_artifacts: bool = True) -> Path:
    """A service run directory: manifest.json + out/ copied from the golden's out/."""

    import shutil

    shutil.copytree(golden / "out", root / "out")
    for path in (root / "out").rglob("*.json"):  # the runner embeds its own --out path
        path.write_text(path.read_text().replace(str(golden / "out"), str(root / "out")))
    artifacts = []
    if with_artifacts:
        for rel, key in artifact_keys(cmp.list_files(root / "out")).items():
            artifacts.append({"path": rel, "role": key.role, "component": key.component,
                              "part_key": key.part_key, "format": key.format})
    manifest = {"run_id": "r1", "run_status": run_status, "error": error, "exit_code": None,
                "stages": stages, "artifacts": artifacts}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_compare_reads_a_service_run_directory(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    run = _service_run(tmp_path / "run", golden, run_status="succeeded",
                       stages=[{"id": "S05.contour", "status": "succeeded"}])
    report = cmp.compare(golden, run, step_checker=fake_step)
    assert report.ok, report.format()
    assert report.run_kind == "service"
    assert any("service manifest artifacts[]" in note for note in report.notes)


def test_service_failure_picks_the_exit_stage_among_failed_stages(tmp_path):
    message = "contour failed the export gate: eps"
    golden = make_golden(tmp_path / "g", outcome=failure("S05.contour", message), summary=None)
    run = _service_run(tmp_path / "run", golden, run_status="failed", error=message, stages=[
        {"id": "S05.contour", "status": "failed", "error": message},
        {"id": "S09.pump", "status": "failed", "error": "pump CAD package failed: x"},
    ])
    view = cmp.load_view(run)
    assert view.outcome["failed_stage"] == "S05.contour"
    assert view.outcome["failed_stages"] == ["S05.contour", "S09.pump"]
    report = cmp.compare(golden, run, step_checker=fake_step)
    assert report.ok, report.format()
    assert any("failed stage sets differ" in note for note in report.notes)


def test_stages_seen_gate_success_and_failure_runs(tmp_path):
    """Review 2026-12-13: a success run that walked other stages is not parity."""

    walked = ["S02.resolve", "S04.performance", "S05.contour", "S14.summary"]
    golden = make_golden(tmp_path / "g", outcome={**SUCCESS, "stages_seen": walked})
    same = make_golden(tmp_path / "same", outcome={**SUCCESS, "stages_seen": list(walked)})
    assert cmp.compare(golden, same, step_checker=fake_step).ok
    skipped = make_golden(tmp_path / "skip", outcome={**SUCCESS, "stages_seen": walked[:2] + walked[3:]})
    report = cmp.compare(golden, skipped, step_checker=fake_step)
    assert {(d.check, d.key) for d in report.differences} == {("outcome", "stages_seen")}
    # the service side reads the walk from outcome.json; without one it is a note
    run = _service_run(tmp_path / "run", golden, run_status="succeeded",
                       stages=[{"id": "S05.contour", "status": "succeeded"}])
    report = cmp.compare(golden, run, step_checker=fake_step)
    assert report.ok and any("stages_seen not compared" in note for note in report.notes)
    (run / "outcome.json").write_text(json.dumps({"exit_code": 0, "stages_seen": walked[:3]}))
    report = cmp.compare(golden, run, step_checker=fake_step)
    assert {d.key for d in report.differences} == {"stages_seen"}
    # a failure golden gates on it too
    message = "contour failed the export gate: eps"
    fail_golden = make_golden(tmp_path / "fg", summary=None,
                              outcome={**failure("S05.contour", message), "stages_seen": walked[:3]})
    fail_run = make_golden(tmp_path / "fr", summary=None,
                           outcome={**failure("S05.contour", message), "stages_seen": walked[:2]})
    assert {d.key for d in cmp.compare(fail_golden, fail_run, step_checker=fake_step).differences} == {
        "stages_seen"}


def test_bare_output_directory_cannot_prove_the_outcome(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    report = cmp.compare(golden, golden / "out", step_checker=fake_step)
    assert {d.check for d in report.differences} == {"outcome"}


def test_golden_with_wrong_schema_is_refused(tmp_path):
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    doc = json.loads((golden / cmp.GOLDEN_FILENAME).read_text())
    doc["schema"] = "something.else"
    (golden / cmp.GOLDEN_FILENAME).write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="schema"):
        cmp.compare(golden, golden, step_checker=fake_step)


def test_compare_module_imports_no_heavy_dependency():
    import subprocess
    import sys

    code = ("import sys; import tests.service.parity.compare; "
            "heavy = [m for m in ('jax', 'numpy', 'cadquery', 'PIL', 'lrekit.application.runner') "
            "if m in sys.modules]; print(heavy)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=cmp.REPO_ROOT, env={**__import__("os").environ,
                                                 "PYTHONPATH": f"{cmp.REPO_ROOT / 'src'}:{cmp.REPO_ROOT}"})
    assert out.stdout.strip() == "[]"


# --------------------------------------------------------------------------- #
# make_goldens.run_case with a fake runner                                      #
# --------------------------------------------------------------------------- #

FAKE_RUNNER = r"""
import json, os, sys
out = sys.argv[1]
print("▸ Build plan")
print("  output " + out)
print("▸ Performance")
sys.stderr.write("a warning on stderr\n")
os.makedirs(os.path.join(out, "pintle"), exist_ok=True)
open(os.path.join(out, "contour.csv"), "w").write("x,r\n0,1\n")
open(os.path.join(out, "pintle", "pintle_tip.step"), "w").write("volume=3.0")
print("▸ Constructing contour")
print("    contour failed the export gate: eps 4.524 outside the chart domain (" + out + ")")
sys.exit(2)
"""


def _fake_run_case(monkeypatch, tmp_path, script: str = FAKE_RUNNER):
    import sys

    case = cmp.CASES_BY_NAME["test_13kn_movable_pintle"]
    monkeypatch.setattr(mg, "runner_command", lambda case, out, python=None: [sys.executable, "-c", script, out])
    monkeypatch.setattr(mg, "baseline_state", lambda sha: {
        "head": sha + "0" * 33, "branch": "test", "head_matches_baseline": True,
        "src_changes_outside_service": [], "exempt_changes": {}, "runner_sha256": "x"})
    monkeypatch.setattr(mg, "inventory", lambda out: cmp.inventory(out, step_checker=fake_step))
    return case, mg.run_case(case, tmp_path / case.name, sha="391385c")


def test_run_case_records_a_failure_golden(monkeypatch, tmp_path):
    case, doc = _fake_run_case(monkeypatch, tmp_path)
    dest = tmp_path / case.name
    assert not (dest / cmp.INCOMPLETE_MARKER).exists()
    assert json.loads((dest / cmp.GOLDEN_FILENAME).read_text()) == json.loads(json.dumps(doc))
    assert doc["run"]["exit_code"] == 2 and doc["run"]["wall_s"] >= 0
    assert doc["run"]["peak_rss_bytes"] > 0
    outcome = doc["outcome"]
    assert outcome["kind"] == "failure" and outcome["failed_stage"] == "S05.contour"
    assert outcome["stages_seen"] == ["S02.resolve", "S04.performance", "S05.contour"]
    assert outcome["message"].startswith("contour failed the export gate")
    assert doc["out_dir"]["given"] == str(dest / "out")      # outside the repo: absolute
    streams = [json.loads(line) for line in (dest / "streams.jsonl").read_text().splitlines()]
    # order within a stream is exact; across the two pipes it is best effort (two reader threads)
    assert ["stderr", "a warning on stderr"] in streams
    assert [line for stream, line in streams if stream == "stdout"][:2] == ["▸ Build plan", "  output " + str(dest / "out")]
    assert {e["path"] for e in doc["inventory"]} == {"contour.csv", "pintle/pintle_tip.step"}
    report = cmp.compare(dest, dest, step_checker=fake_step)
    assert report.ok, report.format()


def test_run_case_refuses_to_overwrite_without_force(monkeypatch, tmp_path):
    case, _doc = _fake_run_case(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="--force"):
        mg.run_case(case, tmp_path / case.name, sha="391385c")
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "keep.txt").write_text("x")
    with pytest.raises(SystemExit, match="not a golden directory"):
        mg.run_case(case, tmp_path / "plain", sha="391385c", force=True)
    assert (tmp_path / "plain" / "keep.txt").exists()


def test_run_case_never_finalises_a_killed_run(monkeypatch, tmp_path):
    script = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    with pytest.raises(SystemExit, match="killed by signal 9"):
        _fake_run_case(monkeypatch, tmp_path, script=script)
    dest = tmp_path / "test_13kn_movable_pintle"
    assert (dest / cmp.INCOMPLETE_MARKER).exists() and not (dest / cmp.GOLDEN_FILENAME).exists()


def test_goldens_record_the_service_identities_and_warn_on_a_lock_change(tmp_path, monkeypatch):
    """Review 2026-12-13 (plan §9 risk 3): goldens are pinned to software_id and the env lock."""

    from tests.service.parity import conftest as parity_conftest

    service = mg.provenance()["service"]
    assert service["software_id"].startswith("sw:") and service["environment_id"].startswith("env:")
    assert set(service) == {"software_id", "environment_id", "env_lock_sha256", "git_sha", "git_dirty"}
    golden = make_golden(tmp_path / "g", outcome=SUCCESS)
    assert parity_conftest.warn_if_environment_differs(golden) is None        # no lock recorded
    doc = json.loads((golden / cmp.GOLDEN_FILENAME).read_text())
    doc["provenance"] = {"service": {"env_lock_sha256": "0" * 64}}
    (golden / cmp.GOLDEN_FILENAME).write_text(json.dumps(doc))
    monkeypatch.setattr(parity_conftest, "_current_env_lock_sha256", lambda: "f" * 64)
    with pytest.warns(UserWarning, match="env lock 000000000000"):
        assert parity_conftest.warn_if_environment_differs(golden)
    monkeypatch.setattr(parity_conftest, "_current_env_lock_sha256", lambda: "0" * 64)
    assert parity_conftest.warn_if_environment_differs(golden) is None
