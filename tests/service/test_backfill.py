"""Builds backfill (IBR-50, plan §6): inferred records in the store, never in builds/.

Synthetic build directories in ``tmp_path`` cover the run-status, stage,
stale-file and refusal rules; one test backfills the real
``builds/_archive_2026-11-05/tests/13kn_sl_full`` into a temporary store
(read-only on the source; skipped when the archive is absent).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

import lrekit
from lrekit import job_cli
from lrekit.service import backfill as bf
from lrekit.service.backfill import (
    BACKFILL_LIMITS,
    STALE_THRESHOLD_S,
    backfill,
    backfill_directory,
    detect_kind,
    main,
    seed_from_catalog,
)
from lrekit.service.manifest import LEGACY_SUMMARY_KEY_ORDER
from lrekit.service.record import read_manifest
from lrekit.service.store import INFERRED_MANIFEST_FILENAME, backfill_dir, backfill_id

SRC = Path(lrekit.__file__).resolve().parent.parent

#: Keys every summary that exists at all carries (the summary block, 4923-5059).
SUMMARY_BLOCK = {key: {} for key in LEGACY_SUMMARY_KEY_ORDER[:LEGACY_SUMMARY_KEY_ORDER.index("material") + 1]}


def _archive() -> Path | None:
    for parent in (SRC, *SRC.parents):
        candidate = parent / "builds" / "_archive_2026-11-05"
        if candidate.is_dir():
            return candidate
    return None


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _runner_build(root: Path, summary: dict | None, files: tuple[str, ...] = ()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("contour.csv", "profile.png", *files):
        _write(root / name)
    if summary is not None:
        _write(root / "summary.json", json.dumps(summary))
    return root


def _snapshot(root: Path) -> list[tuple[str, int, int]]:
    return sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
                  for p in root.rglob("*"))


def _stages(record) -> dict[str, str]:
    return {s.id: s.status for s in record.stages}


# --------------------------------------------------------------------------- #
# run status and stages                                                         #
# --------------------------------------------------------------------------- #

def test_failed_build_writes_only_into_the_store(tmp_path):
    summary = {**SUMMARY_BLOCK, "wall_sizing": {}, "cooling": {}, "structural": {}, "injector": {},
               "electric_pump": {"feasible": True},
               "pump_package": {"status": "failed", "error": "KeyError: 'valid'"}}
    source = _runner_build(tmp_path / "builds" / "run_a", summary)
    before = _snapshot(source)
    store = tmp_path / "store"
    record = backfill_directory(source, store=store)

    assert _snapshot(source) == before  # nothing written, nothing touched
    target = backfill_dir(source, store)
    assert (target / INFERRED_MANIFEST_FILENAME).is_file()
    assert sorted(p.name for p in target.iterdir()) == [INFERRED_MANIFEST_FILENAME]
    assert read_manifest(target, filename=INFERRED_MANIFEST_FILENAME) == record

    assert record.origin == "backfill" and record.run_id == backfill_id(source)
    assert record.run_status == "failed"
    assert record.error == "pump CAD package failed: KeyError: 'valid'"
    assert record.label == "run_a"
    assert (record.workflow, record.submitted_job, record.provenance, record.events) == (None,) * 4
    assert record.package_status == "partial"
    stages = _stages(record)
    assert stages["S09.pump"] == "failed"
    assert {s: stages[s] for s in ("S02.resolve", "S03.thermo", "S04.performance", "S05.contour")} == {
        "S02.resolve": "succeeded", "S03.thermo": "succeeded", "S04.performance": "succeeded",
        "S05.contour": "succeeded"}
    assert all(stages[s] == "blocked" for s in ("S09.throttle_map", "S11.wall_cad", "S14.summary"))
    assert "S11.viewer" not in stages
    assert all(s.source == "backfill" for s in record.stages)
    # limits recorded; every artifact claims nothing
    assert record.extra["backfill_limits"] == BACKFILL_LIMITS
    assert record.extra["backfill_kind"] == "runner_build"
    assert all(a.fidelity.basis == "backfilled" and a.fidelity.achieved is None for a in record.artifacts)
    assert all(a.frame is None for a in record.artifacts)
    assert [m.key for m in record.subassemblies] == [
        "injector_assembly", "thrust_chamber", "fuel_pump", "ox_pump", "electric_drive", "full_engine"]
    assert all(m.placement_basis == "none" for m in record.subassemblies)


def test_succeeded_build_and_fresh_artifact_evidence(tmp_path):
    summary = {**SUMMARY_BLOCK, "wall_geometry": {"stl": "wall.stl"}}
    source = _runner_build(tmp_path / "ok", summary, files=("bde_mesh.png", "wall.stl"))
    record = backfill_directory(source, store=tmp_path / "store")
    stages = _stages(record)
    assert record.run_status == "succeeded" and record.error is None
    assert stages["S14.summary"] == "succeeded"
    assert stages["S12.contour_figures"] == "succeeded"  # bde_mesh.png, same run
    assert stages["S11.wall_cad"] == "succeeded"
    assert stages["S08.injector"] == "skipped"
    assert record.extra["stale_candidates"] == []
    # every present owned key is listed on its owning stage
    listed = sorted(k for s in record.stages for k in s.summary_keys)
    assert listed == sorted(summary)


def test_stale_files_are_listed_and_prove_nothing(tmp_path):
    summary = {**SUMMARY_BLOCK, "wall_geometry": {}}
    source = _runner_build(tmp_path / "mixed", summary, files=("kernel_fan.png", "regen.stl"))
    old = time.time() - STALE_THRESHOLD_S - 3600
    for name in ("kernel_fan.png", "regen.stl"):
        os.utime(source / name, (old, old))
    record = backfill_directory(source, store=tmp_path / "store")
    assert record.extra["stale_candidates"] == ["kernel_fan.png", "regen.stl"]
    stages = _stages(record)
    assert stages["S12.contour_figures"] == "skipped"
    assert stages["S11.regen_cad"] == "skipped"
    assert any("older than summary.json" in w for w in record.warnings)
    assert "summary_mtime" in record.extra


def test_no_summary_and_older_schemas_are_unknown(tmp_path):
    store = tmp_path / "store"
    no_summary = backfill_directory(_runner_build(tmp_path / "13kn_engine", None), store=store)
    assert (no_summary.extra["backfill_kind"], no_summary.run_status) == ("runner_build", "unknown")
    assert no_summary.stages == () and no_summary.extra["summary_present"] is False

    research_dir = tmp_path / "rao_domain_h2_v2"  # a research scan: summary.json, no runner outputs
    _write(research_dir / "smooth_scan.csv")
    _write(research_dir / "summary.json",
           json.dumps({"best": {"x": float("nan")}, "config": {"inf": float("inf")}}))
    research = backfill_directory(research_dir, store=store)
    assert research.run_status == "unknown" and research.stages == ()
    assert research.extra["backfill_kind"] == "unknown"     # no runner summary key
    # unowned keys stay raw; non-finite floats keep their JSON spelling
    assert research.extra["summary_unowned"] == {"best": {"x": "NaN"}, "config": {"inf": "Infinity"}}

    old_schema = backfill_directory(_runner_build(tmp_path / "run_smoke", {"backend": "jax", "Rt": 1}),
                                    store=store)
    assert old_schema.run_status == "unknown"
    # evidenced and implied stages only; nothing said about the rest
    assert _stages(old_schema) == {"S02.resolve": "succeeded", "S03.thermo": "succeeded",
                                   "S04.performance": "succeeded", "S05.contour": "succeeded"}


def test_unreadable_summary_is_unknown_with_a_warning(tmp_path):
    source = _runner_build(tmp_path / "broken", None)
    _write(source / "summary.json", "{not json")
    record = backfill_directory(source, store=tmp_path / "store")
    assert record.run_status == "unknown" and record.stages == ()
    assert any("not valid JSON" in w for w in record.warnings)
    _write(source / "summary.json", "[1, 2]")
    assert any("not an object" in w for w in backfill_directory(source, store=tmp_path / "store").warnings)


def test_rerun_overwrites_the_same_record(tmp_path):
    source = _runner_build(tmp_path / "b", {**SUMMARY_BLOCK, "wall_geometry": {}})
    first = backfill_directory(source, store=tmp_path / "store")
    _write(source / "extra.png")
    second = backfill_directory(source, store=tmp_path / "store")
    assert first.run_id == second.run_id
    assert len(second.artifacts) == len(first.artifacts) + 1
    assert len(list((tmp_path / "store" / "backfill").iterdir())) == 1


def test_skipped_entries_are_recorded(tmp_path):
    source = _runner_build(tmp_path / "s", None)
    _write(source / ".DS_Store")
    record = backfill_directory(source, store=tmp_path / "store")
    assert record.extra["skipped"] == [{"path": ".DS_Store", "reason": "macOS metadata"}]
    assert any("not classified" in w for w in record.warnings)


# --------------------------------------------------------------------------- #
# refusals and kinds                                                            #
# --------------------------------------------------------------------------- #

def test_refuses_to_write_inside_a_source(tmp_path):
    store = tmp_path / "store"
    inside_store = _runner_build(store / "runs" / "x" / "out", None)
    with pytest.raises(ValueError, match="inside the store"):
        backfill_directory(inside_store, store=store)
    source = _runner_build(tmp_path / "builds", None)
    with pytest.raises(ValueError, match="would be inside it"):
        backfill_directory(source, store=source / "store")
    assert not (source / "store").exists()
    with pytest.raises(FileNotFoundError):
        backfill_directory(tmp_path / "missing", store=store)
    with pytest.raises(NotADirectoryError):
        backfill_directory(_write(tmp_path / "f.txt"), store=store)


def test_detect_kind(tmp_path):
    legacy = tmp_path / "v450_20260826_142352"
    _write(legacy / "metadata.txt")
    _write(legacy / "cli_moc.csv")
    assert detect_kind(legacy) == "legacy_csv"
    early = tmp_path / "v001_20260302_164121"
    _write(early / "metadata.txt")
    _write(early / "rao_nozzle_profile.csv")
    assert detect_kind(early) == "legacy_csv"
    cfd = tmp_path / "2026-12-08_top"
    (cfd / "sims" / "key_fields").mkdir(parents=True)
    assert detect_kind(cfd) == "cfd_result"
    sbatch = tmp_path / "cfd2"
    _write(sbatch / "a" / "b" / "run.sbatch")
    assert detect_kind(sbatch) == "cfd_result"
    other = tmp_path / "cea_tables"
    _write(other / "table.npz")
    assert detect_kind(other) == "unknown"
    assert detect_kind(_runner_build(tmp_path / "r", None)) == "runner_build"
    with pytest.raises(NotADirectoryError):
        detect_kind(_write(tmp_path / "x.txt"))


def test_other_kinds_get_records_without_stages(tmp_path):
    legacy = tmp_path / "v450_20260826_142352"
    _write(legacy / "metadata.txt")
    _write(legacy / "cli_moc.csv")
    record = backfill_directory(legacy, store=tmp_path / "store")
    assert (record.extra["backfill_kind"], record.run_status, record.stages) == ("legacy_csv", "unknown", ())
    roles = {a.path: (a.role, a.component) for a in record.artifacts}
    assert roles == {"cli_moc.csv": ("table", "nozzle"), "metadata.txt": ("report", None)}


# --------------------------------------------------------------------------- #
# catalog seeding                                                               #
# --------------------------------------------------------------------------- #

def test_seed_from_catalog_resolves_the_archive_layout(tmp_path):
    archive = tmp_path / "builds" / "_archive"
    _write(archive / "13kn_engine" / "contour.csv")
    _write(archive / "tests" / "a" / "summary.json", "{}")
    _write(archive / "tests" / "b" / "contour.csv")
    _write(archive / "tests" / ".DS_Store")
    _write(archive / "scripts_builds" / "sizewall" / "contour.csv")
    _write(archive / "sizewall" / "contour.csv")  # the builds/ twin of the scripts copy
    entries = [
        {"path": "builds/13kn_engine", "location": "builds", "type": "dir", "file_count": 1},
        {"path": "builds/tests", "location": "builds", "type": "dir", "file_count": 2},
        {"path": "scripts/builds/sizewall", "location": "scripts/builds", "type": "dir", "file_count": 1},
        {"path": "builds/13kn_engine", "location": "builds", "type": "dir", "file_count": 1},
        {"path": "builds/empty", "location": "builds", "type": "dir", "file_count": 0},
        {"path": "builds/flowfield.png", "location": "builds", "type": "file", "file_count": 1},
        {"path": "builds/gone", "location": "builds", "type": "dir", "file_count": 3},
        {"path": "../escape", "location": "builds", "type": "dir", "file_count": 3},
    ]
    catalog = _write(archive / "catalog.json", json.dumps({"repo": str(tmp_path / "nowhere"),
                                                           "entries": entries}))
    assert seed_from_catalog(catalog) == [
        archive / "13kn_engine", archive / "tests" / "a", archive / "tests" / "b",
        archive / "scripts_builds" / "sizewall"]
    with pytest.raises(ValueError):
        seed_from_catalog(_write(tmp_path / "not_a_catalog.json", "{}"))


# --------------------------------------------------------------------------- #
# command line                                                                  #
# --------------------------------------------------------------------------- #

def test_main_exit_codes_and_output(tmp_path, capsys):
    good = _runner_build(tmp_path / "good", {**SUMMARY_BLOCK, "wall_geometry": {}})
    store = tmp_path / "store"
    assert main(["--store", str(store), str(good)]) == 0
    line = capsys.readouterr().out.strip()
    run_id, kind, status, count, path = line.split("\t")
    assert (run_id, kind, status) == (backfill_id(good), "runner_build", "succeeded")
    assert count == "3 artifacts" and path == str(bf.canonical_path(good))

    assert main(["--store", str(store), str(good), str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    assert "backfill failed for" in captured.err and captured.out.count("\n") == 1
    assert main(["--store", str(store)]) == 2
    assert main(["--bogus"]) == 2
    assert main(["--store", str(store), "--catalog", str(tmp_path / "nope.json")]) == 2


def test_detect_kind_review_cases(tmp_path):
    """Review 2026-12-13: CFD results, case sets and workspaces that only contain a case."""

    results = tmp_path / "builds" / "results"
    _write(results / "top_l2_run" / "figures" / "mach.png")              # figures only
    assert detect_kind(results / "top_l2_run") == "cfd_result"
    _write(tmp_path / "set" / "case_set_manifest.json", "{}")
    assert detect_kind(tmp_path / "set") == "cfd_result"
    _write(tmp_path / "foam" / "case" / "system" / "controlDict", "")
    assert detect_kind(tmp_path / "foam") == "cfd_result"
    _write(tmp_path / "workspace" / "opus_b" / "e13" / "cases" / "c1" / "run_slurm.sbatch", "")
    assert detect_kind(tmp_path / "workspace") == "unknown"            # deeper than two levels
    _write(tmp_path / "scan" / "summary.json", json.dumps({"best": 1, "config": {}}))
    assert detect_kind(tmp_path / "scan") == "unknown"                 # no runner summary key
    _write(tmp_path / "runner" / "summary.json", json.dumps({"backend": "jax"}))
    assert detect_kind(tmp_path / "runner") == "runner_build"
    _write(tmp_path / "broken" / "summary.json", "{not json")
    assert detect_kind(tmp_path / "broken") == "runner_build"          # still the runner's file


def test_lrekit_service_backfill_verb(tmp_path, capsys):
    good = _runner_build(tmp_path / "good", None)
    store = tmp_path / "store"
    assert "service" in job_cli.JOB_VERBS
    assert job_cli.main(["service", "backfill", str(good), "--store", str(store)]) == 0
    assert backfill_id(good) in capsys.readouterr().out
    assert (backfill_dir(good, store) / INFERRED_MANIFEST_FILENAME).is_file()
    assert job_cli.main(["service", "frobnicate"]) == 2
    assert job_cli.main(["service"]) == 2


def test_backfill_continues_after_a_failure(tmp_path, capsys):
    good = _runner_build(tmp_path / "good", None)
    records = backfill([tmp_path / "missing", good], store=tmp_path / "store")
    assert [r.run_id for r in records] == [backfill_id(good)]
    assert "missing" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# real reference build (read-only; store in tmp_path)                           #
# --------------------------------------------------------------------------- #

def test_real_13kn_sl_full_backfill(tmp_path):
    archive = _archive()
    source = None if archive is None else archive / "tests" / "13kn_sl_full"
    if source is None or not source.is_dir():
        pytest.skip("builds/_archive_2026-11-05/tests/13kn_sl_full not present")
    before = _snapshot(source)
    store = tmp_path / "store"
    record = backfill_directory(source, store=store)
    assert _snapshot(source) == before
    assert not any(p.name == INFERRED_MANIFEST_FILENAME for p in source.rglob("*"))
    assert record.run_id == backfill_id(source)
    assert len(record.artifacts) == 102
    assert record.run_status == "failed"
    assert record.error == "pump CAD package failed: KeyError: 'valid'"
    assert sum(len(s.summary_keys) for s in record.stages) == 34
    assert record.extra["summary_unowned"] == {}
    stages = _stages(record)
    assert stages["S09.pump"] == "failed" and stages["S08.injector"] == "succeeded"
    assert stages["S11.wall_cad"] == "blocked" and stages["S14.summary"] == "blocked"
    assert {a.component for a in record.artifacts} >= {
        "nozzle", "regen", "injector", "pump", "pump.fuel", "pump.ox", "electrical"}
    stale = set(record.extra["stale_candidates"])
    assert {"wall.stl", "regen.stl", "pintle/pintle_tip.step"} <= stale
    assert not stale & {"summary.json", "contour.csv", "pump.json", "pump/pump_brep/fuel_impeller.step"}
    memberships = {m.key: m for m in record.subassemblies}
    fuel = memberships["fuel_pump"]
    # only the 07-13 B-rep set (the run that wrote summary.json); the 07-03
    # fuel_volute_casing.step is a leftover second volute
    assert len(fuel.members) == 6 and fuel.missing_part_ids == ()
    assert not {m.path for m in fuel.members} & stale
    assert "pump/fuel_volute_casing.step" not in {m.path for m in fuel.members}
    # every injector candidate is stale: only the newest generation (the
    # 07-03 22:03 coaxial set), not the 07-02 reference STLs nor the 07-03
    # 18:40 machined set; noted, interference unchecked
    injector = memberships["injector_assembly"]
    mtimes = [(source / m.path).stat().st_mtime for m in injector.members]
    assert injector.members and max(mtimes) - min(mtimes) < 600
    assert not any(m.path.startswith("pintle/pintle_parts/") for m in injector.members)
    assert "injector_assembly" in record.extra["subassembly_notes"]
    assert injector.interference.checked is False
    # each PartSpec is represented by one generation only
    assert len({m.part_id for m in injector.members}) == len(injector.members)
    # tags agree with the members (api.artifacts(subassembly=...) filters on them)
    for membership in record.subassemblies:
        tagged = {a.path for a in record.artifacts if membership.key in a.subassemblies}
        assert tagged == {m.path for m in membership.members}, membership.key
    on_disk = json.loads((backfill_dir(source, store) / INFERRED_MANIFEST_FILENAME).read_text())
    assert on_disk["origin"] == "backfill" and on_disk["backfill_limits"] == BACKFILL_LIMITS
