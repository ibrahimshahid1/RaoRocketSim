"""Data contracts of the job service (IBR-50, plan §1.2-§1.6, §4, §5).

Fast unit tests: JSON round-trips and validation for every dataclass, the
store layout, manifest immutability, the summary-key ownership map, the banner
map, the sub-assembly registry and the classifier rule table.  Nothing here
runs the runner; the static checks read ``runner.py`` as text.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import lrekit
from lrekit.service import _io
from lrekit.service.api import RunHandle, RunStatus, StageState, ValidationReport
from lrekit.service.backends.base import (
    ArrayHandle,
    BackendCaps,
    BackendHandle,
    BackendStatus,
    ComputeBackend,
    FetchReport,
    JobBundle,
    ResourceRequest,
)
from lrekit.service.backends.local import LocalBackend, LocalReservation
from lrekit.service.cancel import CancelRequest
from lrekit.service.errors import RunRecordImmutableError, UnknownRunError
from lrekit.service.events import (
    BANNER_STAGE_MAP,
    ERROR_STAGE_HINTS,
    Event,
    match_banner,
    match_error_hint,
)
from lrekit.service.legacy import LegacyOutcome
from lrekit.service.manifest import (
    CLASSIFIER_RULES,
    LEGACY_SUMMARY_KEY_ORDER,
    SUMMARY_KEY_ALSO_WRITTEN_BY,
    SUMMARY_KEY_OWNERS,
    ArtifactRecord,
    Derivative,
    DimensionBasis,
    Fidelity,
    Frame,
    Validity,
    summary_fragments,
)
from lrekit.service.provenance import PROVENANCE_PACKAGES, Provenance
from lrekit.service.record import (
    ArgfileRef,
    BackendInfo,
    FileRef,
    GateRecord,
    InputRef,
    JobDocument,
    ModelUse,
    ProvenanceRef,
    RunRecordV2,
    StageRecord,
    read_manifest,
    upgrade_v1_manifest,
    write_manifest,
)
from lrekit.service.stage_ids import LEGACY_STAGE_ORDER, STAGE_IDS
from lrekit.service.store import (
    DEFAULT_STORE,
    STORE_ENV,
    RunPaths,
    backfill_dir,
    check_run_id,
    new_run_id,
    run_paths,
    store_root,
)
from lrekit.service.subassemblies import (
    PART_IDS,
    PART_KEY_TO_PART_ID,
    SUBASSEMBLIES,
    InterferenceCheck,
    SubassemblyDef,
    SubassemblyMember,
    SubassemblyMembership,
    subassemblies_for_part_key,
)

SRC = Path(lrekit.__file__).resolve().parent.parent
RUNNER = SRC / "lrekit" / "application" / "runner.py"
H = "a" * 64
H2 = "b" * 64
TS = "2026-12-12T15:30:12.123456Z"
TS2 = "2026-12-12T15:34:00.000000Z"


def _json_round_trip(obj):
    return type(obj).from_dict(json.loads(json.dumps(obj.to_dict(), allow_nan=False)))


# --------------------------------------------------------------------------- #
# sample factories                                                              #
# --------------------------------------------------------------------------- #

def _artifact(**changes) -> ArtifactRecord:
    base = dict(
        artifact_id="sha256:" + H, path="pump/pump_brep/fuel_impeller.step", bytes=6912334,
        role="cad.part", format="step", component="pump.fuel", part_key="fuel_impeller",
        subassemblies=("fuel_pump", "full_engine"), units={"length": "mm"},
        frame=Frame("engine", "placeholder", tuple(float(i == j) for i in range(4) for j in range(4))),
        fidelity=Fidelity("path_only", achieved="L2", supported_max="L2"),
        dimension_basis=DimensionBasis(
            "pump/pump_brep/fuel_impeller.cad.json",
            {"SOLVED": 14, "RULE": 6, "STANDARD": 2, "MFG": 3, "HEURISTIC": 4, "PLACEHOLDER": 1},
            ("volute_center_radius",),
        ),
        validity=Validity(True, True, 2.1e-5),
        stage="S09.pump", configuration_id="cfg:" + H,
        derivatives=(Derivative("glb", "viewer/fuel_impeller.glb", H2, 0.1, 0.1),),
    )
    base.update(changes)
    return ArtifactRecord(**base)


def _job(**changes) -> JobDocument:
    base = dict(
        job_kind="engine", workflow="design_package",
        legacy_argv=("--no-banner", "--pc", "3.0e6", "--out", "builds/x"),
        argfiles=(ArgfileRef("examples/cli/test.args", "/abs/examples/cli/test.args", H),),
        label="13 kN flowfield",
    )
    base.update(changes)
    return JobDocument(**base)


def _resources() -> ResourceRequest:
    return ResourceRequest(cpus=2, mem_gb=6.0, walltime_s=3600, arch="arm64")


def _record(**changes) -> RunRecordV2:
    base = dict(
        run_id="20261212T153012Z-0123456789ab", job_kind="engine", run_status="running",
        workflow="design_package", package_kind="legacy_runner_outputs",
        digest_version=1, applicability="supported", label="parity",
        created_at=TS, started_at=TS,
        submitted_job=FileRef("job.json", H),
        stages=(
            StageRecord("S02.resolve", "succeeded", TS, TS2, source="legacy_split",
                        summary_keys=("run_defaults", "material")),
            StageRecord("S05.contour", "running", TS2, source="legacy_split",
                        gates=(GateRecord("gate_2e3", True, 0.0, 2e-3),)),
        ),
        artifacts=(_artifact(),),
        subassemblies=(SubassemblyMembership(
            "fuel_pump", "Fuel pump",
            (SubassemblyMember("feed.fuel_pump", "fuel_impeller", "pump/pump_brep/fuel_impeller.step"),),
            (), "placeholder", InterferenceCheck(True, 0.0)),),
        models_used=(ModelUse("injector.cd", "injector.incompressible_orifice", "analytic"),),
        provenance=ProvenanceRef("provenance.json", H, "sw:" + H2),
        backend=BackendInfo("local", "4242", ("mac",), _resources(), "running", {"pgid": 4242}),
    )
    base.update(changes)
    return RunRecordV2(**base)


def _provenance(**changes) -> Provenance:
    base = dict(
        python="3.12.14", platform="macOS-15-arm64", arch="arm64", lrekit_version="0.1.1",
        lrekit_path=str(SRC / "lrekit"),
        packages={name: ("0.6.2" if name.startswith("jax") else None) for name in PROVENANCE_PACKAGES},
        git_sha="391385c" + "0" * 33, git_dirty=True, diff_sha256=H, branch="ibr-50",
    )
    base.update(changes)
    return Provenance(**base)


ROUND_TRIP_SAMPLES = {
    "Frame": lambda: Frame("engine", "interface_derived", tuple(range(16))),
    "Fidelity": lambda: Fidelity("backfilled"),
    "DimensionBasis": lambda: DimensionBasis("wall.cad.json", {"SOLVED": 3}),
    "Validity": lambda: Validity(volume_m3=1e-4),
    "Derivative": lambda: Derivative("vtkjs", "viewer/wall.vtkjs", H),
    "ArtifactRecord": _artifact,
    "ArtifactRecord_minimal": lambda: ArtifactRecord("sha256:" + H, "summary.json", 10, "report", "json"),
    "SubassemblyDef": lambda: SUBASSEMBLIES["injector_assembly"],
    "InterferenceCheck": lambda: InterferenceCheck(True, 12.5),
    "SubassemblyMembership": lambda: SubassemblyMembership("full_engine", "Full engine"),
    "SubassemblyMembership_gaps": lambda: SubassemblyMembership(
        "injector_assembly", "Injector assembly",
        (SubassemblyMember("injector.pintle_tip", "pintle_tip", "pintle/pintle_tip.step"),),
        ("injector.body", "injector.faceplate")),
    "SubassemblyMember": lambda: SubassemblyMember("thrust_chamber.liner", "wall", "wall.step"),
    "InputRef": lambda: InputRef("--frozen-gas-table", "tables/cp.json", "/abs/tables/cp.json",
                                 "inputs/aaaaaaaaaaaa-cp.json", H),
    "JobDocument_staged": lambda: _job(
        legacy_argv=("--no-banner", "--frozen-gas-table", "inputs/aaaaaaaaaaaa-cp.json",
                     "--release-evidence-manifest=inputs/bbbbbbbbbbbb-ev.json"),
        inputs=(InputRef("--frozen-gas-table", "cp.json", "/abs/cp.json",
                         "inputs/aaaaaaaaaaaa-cp.json", H),
                InputRef("--release-evidence-manifest", "ev.json", "/abs/ev.json",
                         "inputs/bbbbbbbbbbbb-ev.json", H2)),
        submit_cwd="/abs"),
    "CancelRequest": lambda: CancelRequest(TS),
    "CancelRequest_memory": lambda: CancelRequest(
        TS, True, "memory", "memory limit 6 GB exceeded (footprint 6.4 GB) in S11.regen_cad",
        "supervisor"),
    "LocalReservation": lambda: LocalReservation("20261212T153012Z-0123456789ab", 4242, 4242, 1,
                                                 12.0, TS),
    "FileRef": lambda: FileRef("job.json", H),
    "ProvenanceRef": lambda: ProvenanceRef("provenance.json", H, "sw:" + H),
    "ArgfileRef": lambda: ArgfileRef("a.args", "/x/a.args", H),
    "JobDocument_legacy": _job,
    "JobDocument_spec": lambda: JobDocument("engine", workflow="analyze",
                                            spec={"mission": {"thrust": "13 kN"}}),
    "JobDocument_comparison": lambda: JobDocument("comparison", members=({"a": 1}, {"b": 2})),
    "GateRecord": lambda: GateRecord("cooling_margin", False, 0.93, 1.2, "Bartz"),
    "StageRecord": lambda: StageRecord("S08.injector", "failed", TS, TS2, error="injector rejected"),
    "ModelUse": lambda: ModelUse("pintle.cd", "pintle_fit_v1", "fitted", "require_evidence", H,
                                 "outside_domain", "research"),
    "BackendInfo": lambda: BackendInfo("slurm", "1234", ("node01", "node02"), _resources()),
    "RunRecordV2": _record,
    "RunRecordV2_worker_provenance": lambda: _record(
        provenance=ProvenanceRef("worker_provenance.json", H2, "sw:" + H),
        submitted_provenance=ProvenanceRef("provenance.json", H, "sw:" + H2),
        warnings=("code changed between submit and start: diff_sha256",)),
    "RunRecordV2_ended": lambda: _record(
        run_status="failed", ended_at=TS2, error="S05.contour failed", exit_code=2,
        verdict=None, package_status="partial",
        stages=(StageRecord("S05.contour", "failed", TS, TS2, error="D-02", source="legacy_split"),),
    ),
    "RunRecordV2_backfill": lambda: RunRecordV2(
        "bf-0123456789abcdef", "engine", "unknown", origin="backfill", events=None,
        extra={"source_path": "/builds/x", "summary_unowned": {"best": {}}},
    ),
    "Event": lambda: Event("r1", 1, TS, "stage_started", "S05.contour"),
    "Event_gate": lambda: Event("r1", 2, TS, "gate", "S07.cooling",
                                {"name": "margin", "value": 1.3, "limit": 1.2, "passed": True}),
    "Event_run_finished": lambda: Event("r1", 9, TS, "run_finished", None,
                                        {"run_status": "succeeded", "verdict": None,
                                         "package_status": "complete"}),
    "Provenance": _provenance,
    "ValidationReport": lambda: ValidationReport(True, warnings=("research tier",), job=_job(),
                                                 resources=_resources(), applicability="research"),
    "ValidationReport_rejected": lambda: ValidationReport(False, errors=("bare argv",)),
    "RunHandle": lambda: RunHandle("r1", "/store/runs/r1", "local", TS, "4242"),
    "StageState": lambda: StageState("S14.summary", "pending"),
    "RunStatus": lambda: RunStatus("r1", "running", "in_progress",
                                   (StageState("S02.resolve", "succeeded"),), None, "running",
                                   "S05.contour", 17, TS),
    "ResourceRequest": _resources,
    "BackendCaps": lambda: BackendCaps("local", 12, 13.5, arch=("arm64",), arrays=True),
    "JobBundle": lambda: JobBundle("r1", "/store/runs/r1", H, "391385c" + "0" * 33),
    "BackendHandle": lambda: BackendHandle("local", "4242", "r1", "/store/runs/r1", TS, {"pgid": 4242}),
    "ArrayHandle": lambda: ArrayHandle("slurm", "777", (
        BackendHandle("slurm", "777_0", "r1", "/s/r1", TS),
        BackendHandle("slurm", "777_1", "r2", "/s/r2", TS)), 2),
    "BackendStatus": lambda: BackendStatus("lost", "4242", TS, None, "pid gone", ("mac",)),
    "FetchReport": lambda: FetchReport(("a.step",), ("b.png",), {"c.stl": "EIO"}, 123),
    "LegacyOutcome": lambda: LegacyOutcome(2, 31.5, True, stages_seen=("S02.resolve", "S05.contour"),
                                           last_stage="S05.contour", failed_stage="S05.contour",
                                           error="contour gate failed"),
    "LegacyOutcome_cancelled": lambda: LegacyOutcome(
        None, 12.0, False, cancelled=True, cancel_trigger="cancel_file",
        stages_seen=("S02.resolve", "S04.performance", "S05.contour"), last_stage="S05.contour"),
    "LegacyOutcome_hinted": lambda: LegacyOutcome(
        2, 200.0, True, stages_seen=("S02.resolve", "S08.injector", "S09.pump"),
        last_stage="S09.pump", hint_stage="S08.injector", failed_stage="S08.injector",
        error="injector gates FAILED — blocking chamber export"),
}


@pytest.mark.parametrize("name", sorted(ROUND_TRIP_SAMPLES))
def test_every_contract_round_trips_through_json(name):
    obj = ROUND_TRIP_SAMPLES[name]()
    assert _json_round_trip(obj) == obj


INVALID = {
    "artifact id not sha256": lambda: _artifact(artifact_id="md5:abc"),
    "artifact path escapes": lambda: _artifact(path="../etc/passwd"),
    "artifact absolute path": lambda: _artifact(path="/etc/passwd"),
    "artifact role unknown": lambda: _artifact(role="drawing"),
    "artifact component unknown": lambda: _artifact(component="turbopump"),
    "artifact tolerances reserved": lambda: _artifact(tolerances={"x": 0.1}),
    "artifact tolerance scheme reserved": lambda: _artifact(tolerance_scheme="ISO 2768"),
    "L4 with load-bearing heuristic": lambda: _artifact(
        fidelity=Fidelity("producer_validated", achieved="L4", supported_max="L4")),
    "L5 never awarded": lambda: Fidelity("producer_validated", achieved="L5"),
    "backfilled claims fidelity": lambda: Fidelity("backfilled", achieved="L2"),
    "achieved above ceiling": lambda: Fidelity("path_only", achieved="L3", supported_max="L2"),
    "transform not 16": lambda: Frame("engine", "placeholder", (1.0, 2.0)),
    "transform non-finite": lambda: Frame("engine", "placeholder", (float("nan"),) * 16),
    "dim class unknown": lambda: DimensionBasis("x.cad.json", {"GUESS": 1}),
    "negative volume": lambda: Validity(volume_m3=-1.0),
    "derivative bad sha": lambda: Derivative("glb", "viewer/x.glb", "xyz"),
    "subassembly unknown part": lambda: SubassemblyDef("x", "X", ("feed.turbine",)),
    "unchecked overlap": lambda: InterferenceCheck(False, 1.0),
    "engine job without workflow": lambda: _job(workflow=None),
    "engine job with spec and argv": lambda: _job(spec={"mission": {}}),
    "legacy argv outside design_package": lambda: _job(workflow="analyze"),
    "unexpanded argfile": lambda: _job(legacy_argv=("@examples/cli/x.args",)),
    "comparison of one": lambda: JobDocument("comparison", members=({"a": 1},)),
    "job schema mismatch": lambda: _job(schema_version="2.0.0"),
    "failed stage without error": lambda: StageRecord("S05.contour", "failed"),
    "succeeded stage with error": lambda: StageRecord("S05.contour", "succeeded", error="x"),
    "malformed stage id": lambda: StageRecord("contour", "running"),
    "naive timestamp": lambda: StageRecord("S05.contour", "running", "2026-12-12T15:30:12"),
    "fitted model without bundle": lambda: ModelUse("q", "m", "fitted"),
    "run status unknown on service run": lambda: _record(run_status="unknown"),
    "ended without ended_at": lambda: _record(run_status="succeeded", stages=()),
    "running with ended_at": lambda: _record(ended_at=TS2),
    "ended with running stage": lambda: _record(run_status="succeeded", ended_at=TS2),
    "duplicate stage ids": lambda: _record(stages=(StageRecord("S02.resolve", "pending"),
                                                   StageRecord("S02.resolve", "pending"))),
    "hardware release": lambda: _record(hardware_release=True),
    "bad configuration id": lambda: _record(configuration_id="cfg:123"),
    "schema major 3": lambda: _record(schema_version="3.0.0"),
    "extra shadows field": lambda: _record(extra={"run_status": "x"}),
    "bad run id": lambda: _record(run_id="../evil"),
    "event seq zero": lambda: Event("r1", 0, TS, "log", None, {"stream": "stdout", "line": ""}),
    "event stage missing": lambda: Event("r1", 1, TS, "stage_started"),
    "event payload missing": lambda: Event("r1", 1, TS, "gate", None, {"name": "x"}),
    "event type unknown": lambda: Event("r1", 1, TS, "succeeded"),
    "provenance partial packages": lambda: _provenance(packages={"jax": "0.6.2"}),
    "provenance dirty without diff": lambda: _provenance(diff_sha256=None),
    "provenance clean with diff": lambda: _provenance(git_dirty=False),
    "report ok with errors": lambda: ValidationReport(True, errors=("x",)),
    "report not ok without errors": lambda: ValidationReport(False),
    "run handle relative dir": lambda: RunHandle("r1", "runs/r1", "local", TS),
    "status with unknown verdict": lambda: RunStatus("r1", "running", "in_progress", verdict="PASS"),
    "resources zero cpus": lambda: ResourceRequest(cpus=0),
    "resources bad arch": lambda: ResourceRequest(arch="riscv"),
    "bundle relative dir": lambda: JobBundle("r1", "runs/r1"),
    "backend state unknown": lambda: BackendStatus("done", "1", TS),
    "array without members": lambda: ArrayHandle("slurm", "1", (), 1),
    "outcome success with failed stage": lambda: LegacyOutcome(0, 1.0, True, failed_stage="S05.contour"),
    "outcome without exit or exception": lambda: LegacyOutcome(None, 1.0, False),
    "outcome failed without error": lambda: LegacyOutcome(2, 1.0, True, failed_stage="S05.contour"),
    "outcome cancelled without trigger": lambda: LegacyOutcome(None, 1.0, False, cancelled=True),
    "outcome trigger without cancel": lambda: LegacyOutcome(0, 1.0, True, cancel_trigger="sigterm"),
    "outcome unknown trigger": lambda: LegacyOutcome(None, 1.0, False, cancelled=True,
                                                     cancel_trigger="sigkill"),
    "input outside inputs dir": lambda: InputRef("--frozen-gas-table", "cp.json", "/abs/cp.json",
                                                 "cp.json", H),
    "input relative source": lambda: InputRef("--frozen-gas-table", "cp.json", "cp.json",
                                              "inputs/x-cp.json", H),
    "input not in argv": lambda: _job(inputs=(InputRef("--frozen-gas-table", "cp.json",
                                                       "/abs/cp.json", "inputs/x-cp.json", H),)),
    "inputs without legacy argv": lambda: JobDocument(
        "engine", workflow="analyze", spec={},
        inputs=(InputRef("--frozen-gas-table", "c", "/abs/c", "inputs/x-c", H),)),
    "relative submit cwd": lambda: _job(submit_cwd="examples/cli"),
    "member not a PartSpec": lambda: SubassemblyMember("feed.turbine", "x", "x.step"),
    "member path escapes": lambda: SubassemblyMember("thrust_chamber.liner", "wall", "../wall.step"),
    "membership of part keys": lambda: SubassemblyMembership("fuel_pump", "Fuel pump", ("fuel_impeller",)),
    "membership duplicate path": lambda: SubassemblyMembership("thrust_chamber", "Thrust chamber", (
        SubassemblyMember("thrust_chamber.liner", "wall", "wall.step"),
        SubassemblyMember("thrust_chamber.liner", "wall", "wall.step"))),
    "membership member also missing": lambda: SubassemblyMembership(
        "thrust_chamber", "Thrust chamber",
        (SubassemblyMember("thrust_chamber.liner", "wall", "wall.step"),), ("thrust_chamber.liner",)),
    "cancel memory without detail": lambda: CancelRequest(TS, True, "memory"),
    "cancel unknown reason": lambda: CancelRequest(TS, reason="bored"),
    "cancel unknown requester": lambda: CancelRequest(TS, requested_by="cron"),
    "cancel naive time": lambda: CancelRequest("2026-12-12T15:30:12"),
    "run finished without status": lambda: Event("r1", 1, TS, "run_finished", None, {"verdict": None}),
    "empty run warning": lambda: _record(warnings=("",)),
    "reservation zero pid": lambda: LocalReservation("r1", 0, 1, 1, 1.0, TS),
}


@pytest.mark.parametrize("name", sorted(INVALID))
def test_contracts_refuse_invalid_values(name):
    with pytest.raises(ValueError):
        INVALID[name]()


def test_from_dict_refuses_unknown_and_missing_keys():
    doc = _artifact().to_dict()
    with pytest.raises(ValueError, match="unknown keys"):
        ArtifactRecord.from_dict({**doc, "colour": "red"})
    doc.pop("role")
    with pytest.raises(ValueError, match="missing required keys"):
        ArtifactRecord.from_dict(doc)
    with pytest.raises(ValueError, match="unknown keys"):
        JobDocument.from_dict({**_job().to_dict(), "argv": []})


def test_run_record_preserves_unknown_top_level_keys():
    doc = {**_record().to_dict(), "future_key": {"x": 1}}
    record = RunRecordV2.from_dict(doc)
    assert record.extra == {"future_key": {"x": 1}}
    assert record.to_dict()["future_key"] == {"x": 1}


# --------------------------------------------------------------------------- #
# immutability and the atomic writer                                            #
# --------------------------------------------------------------------------- #

def test_ended_record_is_immutable(tmp_path):
    record = _record()
    ended = record.evolve(
        run_status="succeeded", ended_at=TS2, package_status="complete",
        stages=tuple(s if s.status != "running" else StageRecord(s.id, "succeeded", s.started_at, TS2)
                     for s in record.stages),
    )
    assert ended.ended
    with pytest.raises(RunRecordImmutableError):
        ended.evolve(label="changed")

    run_dir = tmp_path / record.run_id
    run_dir.mkdir()
    write_manifest(run_dir, record)
    write_manifest(run_dir, ended)
    write_manifest(run_dir, ended)  # byte-identical rewrite is allowed
    with pytest.raises(RunRecordImmutableError):
        write_manifest(run_dir, record)
    assert read_manifest(run_dir) == ended


def test_service_manifest_must_live_in_its_run_directory(tmp_path):
    with pytest.raises(ValueError, match="directory of that name"):
        write_manifest(tmp_path, _record())


def test_atomic_writer_matches_v1_serialisation_and_refuses_nan(tmp_path):
    payload = {"b": [1, 2.5, None], "a": {"z": "ω", "y": True}}
    path = tmp_path / "m.json"
    digest = _io.atomic_write_json(path, payload)
    text = path.read_text(encoding="utf-8")
    # run_record._write_json: indent=2, sort_keys=True, allow_nan=False, trailing newline
    assert text == json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert digest == _io.sha256_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError):
        _io.atomic_write_json(path, {"x": float("nan")})
    assert path.read_text(encoding="utf-8") == text
    assert not list(tmp_path.glob(".*.tmp"))


def test_canonical_json_has_no_stringifying_fallback():
    assert _io.canonical_json({"b": 1, "a": [1.5]}) == '{"a":[1.5],"b":1}'
    with pytest.raises(TypeError):
        _io.canonical_json({"p": Path("/x")})


def test_v1_manifest_upgrades_with_v1_keys_kept():
    v1 = {
        "schema_version": "1.0.0", "run_id": "0123456789abcdef0123456789abcdef",
        "job_digest": H, "package_kind": "analysis_reports", "package_status": "complete",
        "run_status": "completed", "requested_reports": ["summary"],
        "reports": {"summary": {"path": "summary.json", "sha256": H, "status": "available"}},
        "hardware_release": False, "submitted_job": {"path": "job.json", "sha256": H},
        "verdict": "MET", "exit_code": 0, "unavailable_reports": [],
    }
    record = RunRecordV2.from_dict(v1)
    assert record.run_status == "succeeded" and record.origin == "v1_upgrade"
    assert record.job_digest == H and record.reports["summary"]["status"] == "available"
    assert record.events is None and record.digest_version == 1
    with pytest.raises(ValueError):
        upgrade_v1_manifest({**v1, "run_status": "exploded"})


# --------------------------------------------------------------------------- #
# store                                                                         #
# --------------------------------------------------------------------------- #

def test_store_root_precedence(tmp_path):
    assert store_root(tmp_path / "a", env={STORE_ENV: str(tmp_path / "b")}) == (tmp_path / "a").resolve()
    assert store_root(env={STORE_ENV: str(tmp_path / "b")}) == (tmp_path / "b").resolve()
    assert store_root(env={}) == Path(DEFAULT_STORE).expanduser().resolve()


def test_run_ids_are_safe_and_chronological():
    first, second = new_run_id(), new_run_id()
    assert re.match(r"^\d{8}T\d{6}Z-[0-9a-f]{12}$", first) and first != second
    for bad in ("", "../x", "a/b", ".hidden", "x" * 200, None):
        with pytest.raises(ValueError):
            check_run_id(bad)


def test_run_paths_layout_and_create(tmp_path):
    paths = run_paths("20261212T153012Z-0123456789ab", tmp_path)
    assert paths.root == tmp_path.resolve() / "runs" / paths.run_id
    assert [p.name for p in (paths.job, paths.manifest, paths.provenance, paths.events,
                             paths.log, paths.cancel_flag, paths.out, paths.viewer)] == [
        "job.json", "manifest.json", "provenance.json", "events.jsonl", "log.txt", "CANCEL",
        "out", "viewer"]
    with pytest.raises(UnknownRunError):
        paths.require()
    paths.create()
    assert paths.out.is_dir() and paths.viewer.is_dir() and paths.require() is paths
    with pytest.raises(FileExistsError):
        RunPaths(paths.store, paths.run_id).create()


def test_backfill_records_never_land_in_the_source(tmp_path):
    source = tmp_path / "builds" / "13kn_sl_full"
    target = backfill_dir(source, tmp_path / "store")
    assert target.parent == (tmp_path / "store").resolve() / "backfill"
    assert source.resolve() not in target.parents
    assert target == backfill_dir(source, tmp_path / "store")


# --------------------------------------------------------------------------- #
# summary-key ownership (plan §1.3)                                             #
# --------------------------------------------------------------------------- #

#: Top-level keys of builds/_archive_2026-11-05/tests/13kn_sl_full/summary.json.
REFERENCE_SUMMARY_KEYS = (
    "backend", "contour_method", "Rt", "epsilon", "length_pct", "gamma", "run_defaults",
    "max_scaled", "gate_2e3", "reliability", "contour_reliability", "theta_N_deg",
    "theta_E_deg", "Cf", "thrust_closure", "exit_radius", "throat_geometry", "chamber",
    "hardware_qualified", "configuration_id", "physical_release_readiness",
    "model_registry_audit", "model_provenance", "spray_cstar_coupling", "flow_model_gates",
    "performance", "material", "wall_sizing", "wall_profile", "cooling", "structural",
    "injector", "electric_pump", "pump_package",
)


def test_reference_summary_keys_all_have_owners():
    assert len(REFERENCE_SUMMARY_KEYS) == 34
    assert set(REFERENCE_SUMMARY_KEYS) <= set(SUMMARY_KEY_OWNERS)
    fragments, unowned = summary_fragments({k: None for k in REFERENCE_SUMMARY_KEYS})
    assert unowned == {}
    assert set(fragments) == {"S02.resolve", "S03.thermo", "S04.performance", "S05.contour",
                              "S07.wall_sizing", "S07.cooling", "S07.structural",
                              "S08.injector", "S09.pump", "S14.summary"}


def test_summary_owners_follow_the_plan_table():
    plan_rows = {
        "S02.resolve": ("run_defaults", "material"),
        "S03.thermo": ("gamma", "Rt"),
        "S04.performance": ("performance", "Cf", "thrust_closure"),
        "S05.contour": ("backend", "contour_method", "epsilon", "length_pct", "theta_N_deg",
                        "theta_E_deg", "contour_reliability", "gate_2e3", "throat_geometry",
                        "chamber", "exit_radius"),
        "S07.wall_sizing": ("wall_sizing", "wall_profile"),
        "S07.cooling": ("cooling",),
        "S07.structural": ("structural",),
        "S08.injector": ("injector", "spray_cstar_coupling"),
        "S09.pump": ("electric_pump", "pump_package"),
        "S14.summary": ("configuration_id", "hardware_qualified", "physical_release_readiness",
                        "model_registry_audit", "model_provenance", "flow_model_gates",
                        "reliability"),
    }
    for stage, keys in plan_rows.items():
        for key in keys:
            assert SUMMARY_KEY_OWNERS[key] == stage, key
    assert set(SUMMARY_KEY_OWNERS.values()) <= STAGE_IDS
    for key, writers in SUMMARY_KEY_ALSO_WRITTEN_BY.items():
        assert key in SUMMARY_KEY_OWNERS and set(writers) <= STAGE_IDS


def test_legacy_key_order_covers_every_current_owner():
    assert len(set(LEGACY_SUMMARY_KEY_ORDER)) == len(LEGACY_SUMMARY_KEY_ORDER)
    assert set(LEGACY_SUMMARY_KEY_ORDER) | {"injector_cad"} == set(SUMMARY_KEY_OWNERS)


def test_every_runner_summary_key_has_an_owner():
    """Static: a new ``summary["k"] = ...`` in the runner must get an owner here."""

    text = RUNNER.read_text(encoding="utf-8")
    assigned = set(re.findall(r'summary\[\s*"([A-Za-z0-9_]+)"\s*\]\s*=', text))
    born = text.index("    summary = {\n")
    block = text[born:text.index("\n    }\n", born)]
    literal = set(re.findall(r'^\s{8}"([A-Za-z0-9_]+)":', block, flags=re.M))
    assert {"backend", "Rt", "chamber", "exit_radius"} <= literal
    missing = sorted((assigned | literal) - set(SUMMARY_KEY_OWNERS))
    assert missing == []


def _find_reference_build() -> Path | None:
    for parent in (SRC, *SRC.parents):
        candidate = parent / "builds" / "_archive_2026-11-05" / "tests" / "13kn_sl_full"
        if (candidate / "summary.json").is_file():
            return candidate
    return None


def test_real_reference_summary_when_available():
    build = _find_reference_build()
    if build is None:
        pytest.skip("builds/_archive_2026-11-05/tests/13kn_sl_full not present")
    summary = json.loads((build / "summary.json").read_text(encoding="utf-8"))
    assert tuple(summary) == REFERENCE_SUMMARY_KEYS


# --------------------------------------------------------------------------- #
# banner map (plan §1.6)                                                        #
# --------------------------------------------------------------------------- #

BANNER_LINES = {
    "   ██╗     ██████╗ ███████╗      LREKit": "S02.resolve",
    "▸ Build plan": "S02.resolve",
    "▸ Performance  (LOX/RP-1)": "S04.performance",
    "▸ Constructing contour  (rao-bvp, jax)": "S05.contour",
    "▸ MOC construction  (kernel fan, Rao topology, BDE net + diagnostics)": "S12.contour_figures",
    "▸ Flow field  (resolved MOC Mach/p/theta/T + characteristics)": "S12.contour_figures",
    "▸ Animation  (GIF; use show=True in Python for a live window)": "S12.contour_figures",
    "▸ Sizing wall + channels  (thermal + SP-125 eq.4-31 structural)": "S07.wall_sizing",
    "▸ Sizing channels  (from the cooling requirement)": "S07.wall_sizing",
    "▸ Cooling analysis  (Bartz + Sieder-Tate)": "S07.cooling",
    "    wall stress 312 MPa  (yield 400 MPa)": "S07.structural",
    "▸ Injector  (pintle, liquid/liquid, sized from the ṁ split)": "S08.injector",
    "▸ Electric pump  (drive, battery, impeller, inducer, diffuser)": "S09.pump",
    "    Throttle map  (Pc∝f^1; commanded hydraulic areas, no actuator kinematics)": "S09.throttle_map",
    "    wrote pintle/ package (9 files)": "S11.injector_package",
    "    requested pintle CAD package failed a required geometry/export gate: x": "S11.injector_package",
    "    wrote 8 injector diagnostic PNGs (gates, spray)": "S12.injector_figures",
    "▸ Injector interface  (pressure load + faceplate + bolt pattern)": "S10.interface",
    "    wall STL: watertight solid, 1.2 L, 0 boundary edges": "S11.wall_cad",
    "    wall thickness is a uniform reference input, not a thermostructural design.": "S11.wall_cad",
    "▸ Regen geometry  (the coils)": "S11.regen_cad",
    "    wrote engine_assembly.step (7 placed bodies)": "S11.assembly",
    "▸ Done  →  /store/runs/r1/out/": "S14.summary",
}


@pytest.mark.parametrize("line", sorted(BANNER_LINES))
def test_banner_lines_map_to_stages(line):
    expected = BANNER_LINES[line]
    assert match_banner(line) == expected
    coloured = line.replace("▸ ", "\033[36m▸ \033[1m", 1) + "\033[0m"
    assert match_banner(coloured + "\n") == expected


def test_ordinary_lines_are_not_banners():
    for line in ("    Injector sized ✓", "    wrote contour.csv", "", "Injector interface",
                 "    pump package: note", "▸ Materials catalog  (select with --material)"):
        assert match_banner(line) is None, line


def test_every_runner_banner_title_is_mapped():
    """Static: every ``"▸ " + bold("Title")`` in the pipeline must reach a stage."""

    text = RUNNER.read_text(encoding="utf-8")
    titles = set(re.findall(r'"▸ " \+ bold\("([^"]+)"\)', text))
    assert {"Build plan", "Performance", "Constructing contour", "Done"} <= titles
    unmapped = sorted(t for t in titles - {"Materials catalog"} if match_banner(f"▸ {t}") is None)
    assert unmapped == []


def test_error_hints_attribute_thermo_failures():
    assert match_error_hint("lrekit: error: nozzle expansion rejected: eps too low") == "S03.thermo"
    assert match_error_hint("run.py: error: could not resolve propellant 'X': nope") == "S03.thermo"
    assert match_error_hint("RuntimeError: requested engine assembly failed a required "
                            "placement/export gate: overlap") == "S11.assembly"
    assert match_error_hint("    CAD export failed: no solid") == "S11.wall_cad"
    assert match_error_hint("    injector sized ✓") is None
    assert set(BANNER_STAGE_MAP.values()) | set(ERROR_STAGE_HINTS.values()) <= STAGE_IDS


def test_event_json_line_round_trip():
    event = Event("r1", 3, TS, "log", "S05.contour", {"stream": "stderr", "line": "ω ✓"})
    line = event.to_json_line()
    assert line.endswith("\n") and "\n" not in line[:-1]
    assert Event.from_json_line(line) == event
    with pytest.raises(ValueError):
        Event.from_json_line("{not json")


# --------------------------------------------------------------------------- #
# stage ids, sub-assemblies, classifier rules                                   #
# --------------------------------------------------------------------------- #

def test_stage_registry_covers_the_plan_table():
    assert len(LEGACY_STAGE_ORDER) == len(set(LEGACY_STAGE_ORDER)) == 19
    assert LEGACY_STAGE_ORDER[0] == "S02.resolve" and LEGACY_STAGE_ORDER[-1] == "S14.summary"


def test_part_ids_match_the_engine_part_manifest():
    from lrekit.optimization.build import ENGINE_PART_MANIFEST

    assert PART_IDS == tuple(spec.part_id for spec in ENGINE_PART_MANIFEST)
    assert len(PART_IDS) == 27


def test_subassembly_registry():
    assert set(SUBASSEMBLIES) == {"injector_assembly", "thrust_chamber", "fuel_pump", "ox_pump",
                                  "electric_drive", "full_engine"}
    assert SUBASSEMBLIES["full_engine"].part_ids == PART_IDS
    assert set(PART_KEY_TO_PART_ID.values()) <= set(PART_IDS)
    assert subassemblies_for_part_key("fuel_impeller") == ("fuel_pump", "full_engine")
    assert subassemblies_for_part_key("oxidizer_motor") == ("electric_drive", "full_engine")
    assert subassemblies_for_part_key("pintle_tip") == ("injector_assembly", "full_engine")
    assert subassemblies_for_part_key("engine_assembly") == ()


#: File inventory of builds/_archive_2026-11-05/tests/13kn_sl_full (102 files).
REFERENCE_FILES = textwrap.dedent("""\
    bde_mesh.png channel_march.png contour.csv cooling_profile.png cross_section.png
    injector_atomization.png injector_cross_section.png injector_gates.png
    injector_hydraulics.png injector_manifold.png injector_spray.png injector_stability.png
    injector_thermal.png jacket.stl kernel_fan.png pintle.json pintle/annular_sleeve.step
    pintle/faceplate.step pintle/injector_assembly_machined.step pintle/injector_body.step
    pintle/injector_face_machined.step pintle/injector_manufacturing_report.json
    pintle/orifice_plate.step pintle/pintle_body.step pintle/pintle_cross_section.png
    pintle/pintle_dimensions.csv pintle/pintle_parameters.json
    pintle/pintle_parts/annular_sleeve.stl pintle/pintle_parts/injector_face.stl
    pintle/pintle_parts/pintle_rod.stl pintle/pintle_parts/pintle_tip.stl
    pintle/pintle_post_slotted.step pintle/pintle_reference.stl pintle/pintle_schematic.svg
    pintle/pintle_tip.step profile.png pump_bom.json pump_reference_geometry.json pump.json
    pump/pump_dimensions.csv pump/pump_parameters.json
    pump/pump_reference_assembly_layout.json pump/pump_reference_assembly.stl
    pump/pump_brep/pump_cad_units.json pump/pump_brep/shared_battery_pack.step
    pump/pump_brep/shared_battery_pack.stl pump/pump_parts/shared_battery_pack.stl
    rao_topology.png regen_3d.png regen.stl separation_contour.png structural_life.png
    summary.json wall.stl
    """).split()
for _role in ("fuel", "oxidizer"):
    REFERENCE_FILES += [f"pump/pump_brep/{_role}_{b}.{ext}"
                        for b in ("diffuser_ring", "impeller", "inducer", "inverter", "motor",
                                  "shaft", "volute_body", "volute_casing", "volute_front_cover")
                        for ext in ("step", "stl")]
    REFERENCE_FILES += [f"pump/pump_brep/{_role}_pump.step"]
    REFERENCE_FILES += [f"pump/pump_parts/{_role}_{b}.stl"
                        for b in ("diffuser_volute", "impeller", "inducer", "inverter", "motor")]


def _first_rule(relpath: str):
    return next(r for r in CLASSIFIER_RULES if fnmatch.fnmatchcase(relpath, r.pattern))


def test_classifier_rules_place_every_reference_file():
    assert len(REFERENCE_FILES) == len(set(REFERENCE_FILES)) == 102
    components = set()
    for relpath in REFERENCE_FILES:
        rule = _first_rule(relpath)
        assert rule.role != "other", relpath
        if relpath != "summary.json":
            assert rule.component is not None, relpath
        components.add(rule.component)
    assert {"nozzle", "regen", "injector", "pump", "pump.fuel", "pump.ox",
            "electrical"} <= components
    assert _first_rule("pump/pump_brep/fuel_motor.step").component == "electrical"
    assert _first_rule("pump/pump_brep/fuel_pump.step").role == "cad.assembly"
    assert _first_rule("pintle/injector_assembly_machined.step").role == "cad.assembly"
    assert _first_rule("wall.cad.json").sidecar
    assert _first_rule("weird.bin").role == "other"
    assert CLASSIFIER_RULES[-1].pattern == "*"


def test_envelopes_and_proxies_are_never_parts():
    """pump_parts prisms, the regen coil proxy and reference envelopes are meshes (part_key kept)."""

    for relpath, component, part_key in (
            ("pump/pump_parts/fuel_impeller.stl", "pump.fuel", "{stem}"),
            ("pump/pump_parts/oxidizer_diffuser_volute.stl", "pump.ox", "{stem}"),
            ("pump/pump_parts/fuel_motor.stl", "electrical", "{stem}"),
            ("pump/pump_parts/shared_battery_pack.stl", "electrical", "{stem}"),
            ("pump/pump_reference_assembly.stl", "pump", "pump_reference_assembly"),
            ("regen.stl", "regen", "regen"),
            ("pintle/pintle_reference.stl", "injector", "pintle_reference")):
        rule = _first_rule(relpath)
        assert (rule.role, rule.component, rule.part_key) == ("mesh", component, part_key), relpath
    for relpath in ("pump/pump_brep/fuel_impeller.step", "pump/pump_brep/fuel_impeller.stl",
                    "regen.step", "wall.stl", "pintle/pintle_tip.step",
                    "pintle/pintle_parts/pintle_tip.stl"):
        assert _first_rule(relpath).role == "cad.part", relpath
    # in the reference build, a cad.part part key repeats only across directories,
    # never because of an envelope (the brep STL sibling is demoted by classify)
    parts = [r for r in REFERENCE_FILES if _first_rule(r).role == "cad.part"]
    assert not any(r.startswith("pump/pump_parts/") for r in parts)
    assert "regen.stl" not in parts


# --------------------------------------------------------------------------- #
# protocol and import weight                                                    #
# --------------------------------------------------------------------------- #

def test_backend_caps_admission_reasons():
    caps = BackendCaps("local", 12, 13.5, arch=("arm64",))
    assert caps.admits(ResourceRequest(cpus=2, mem_gb=6.0)) == []
    reasons = caps.admits(ResourceRequest(cpus=16, mem_gb=14.0, arch="x86_64"))
    assert len(reasons) == 3


def test_local_backend_declares_the_protocol_surface():
    import inspect

    from lrekit.service.backends import local

    protocol_methods = ("capabilities", "submit", "submit_array", "status", "cancel",
                        "stream_events", "fetch_artifacts")
    for name in protocol_methods:
        assert callable(getattr(ComputeBackend, name))
        assert callable(getattr(LocalBackend, name))
    assert LocalBackend.name == "local"
    assert "tie_to_submitter" in inspect.signature(LocalBackend).parameters
    assert callable(local.dispatch_pending) and callable(local.release_reservation)


def test_provenance_software_id_is_content_addressed():
    first = _provenance()
    assert re.match(r"^sw:[0-9a-f]{64}$", first.software_id)
    assert first.software_id == _provenance().software_id
    assert first.software_id != _provenance(branch="main").software_id


def test_provenance_differences_name_fields_and_packages():
    from lrekit.service.provenance import FATAL_PROVENANCE_FIELDS, provenance_differences

    submitted = _provenance()
    assert provenance_differences(submitted, _provenance()) == ()
    packages = {**submitted.packages, "numpy": "2.2.0"}
    actual = _provenance(diff_sha256=H2, packages=packages, lrekit_path="/elsewhere/src/lrekit")
    assert provenance_differences(submitted, actual) == (
        "lrekit_path", "packages.numpy", "diff_sha256")
    assert FATAL_PROVENANCE_FIELDS == ("lrekit_path",)
    # different code, same configuration: the software id must change
    assert actual.software_id != submitted.software_id


def test_pintle_reference_assembly_is_not_a_part():
    assert (_first_rule("pintle/pintle_reference.step").role,
            _first_rule("pintle/pintle_reference.step").part_key) == ("cad.assembly", "pintle_reference")
    assert _first_rule("pintle/pintle_reference.stl").role == "mesh"
    assert _first_rule("pintle/pintle_parts/pintle_rod.step").role == "cad.part"


def test_service_package_import_stays_light():
    """The API process imports the service; it must never pull in JAX or the runner (§1.6)."""

    code = textwrap.dedent("""
        import importlib, json, pkgutil, sys
        import lrekit.service as service
        for info in pkgutil.walk_packages(service.__path__, "lrekit.service."):
            importlib.import_module(info.name)
        heavy = ["jax", "numpy", "scipy", "matplotlib", "cadquery", "lrekit.optimization",
                 "lrekit.application.runner", "fastapi", "pydantic", "trimesh"]
        print(json.dumps({"file": service.__file__,
                          "heavy": sorted(m for m in heavy if m in sys.modules)}))
    """)
    env = {**os.environ, "PYTHONPATH": str(SRC), "MPLBACKEND": "Agg"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=120, env=env, cwd=str(SRC))
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert Path(report["file"]).resolve() == SRC / "lrekit" / "service" / "__init__.py"
    assert report["heavy"] == []
