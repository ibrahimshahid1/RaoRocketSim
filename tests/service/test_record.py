"""RunRecordV2, job.json and the run-ending helpers (IBR-50, plan §1.4).

``tests/service/test_contracts.py`` covers JSON round trips and refusals of
malformed values for every contract.  This file pins the behaviour the API
and backends depend on: the invariants of ``JobDocument``/``StageRecord``/
``RunRecordV2``, manifest immutability on disk, ``end_unstarted`` (the one
shape every pre-launch ending takes), ``publish_final`` (the write order
clients rely on) and ``store.run_ids`` (the dispatcher's FIFO order).
Fast; no processes.
"""

from __future__ import annotations

import json

import pytest

from lrekit.service import _io
from lrekit.service.errors import RunRecordImmutableError
from lrekit.service.record import (
    ArgfileRef,
    FileRef,
    InputRef,
    JobDocument,
    RunRecordV2,
    StageRecord,
    blocked_stages,
    end_unstarted,
    publish_final,
    read_manifest,
    write_manifest,
)
from lrekit.service.stage_ids import LEGACY_RUNNER_STAGES
from lrekit.service.store import INFERRED_MANIFEST_FILENAME, RunPaths, run_ids

H = "a" * 64
TS = "2026-12-12T15:30:12.123456Z"
TS2 = "2026-12-12T15:34:00.000000Z"
RUN_ID = "20261212T153012Z-0123456789ab"


def _queued(**changes) -> RunRecordV2:
    base = dict(
        run_id=RUN_ID, job_kind="engine", run_status="queued", workflow="design_package",
        created_at=TS, submitted_job=FileRef("job.json", H),
        stages=tuple(StageRecord(s, "pending", source="legacy_split") for s in LEGACY_RUNNER_STAGES),
    )
    base.update(changes)
    return RunRecordV2(**base)


def _events(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- #
# job.json                                                                      #
# --------------------------------------------------------------------------- #

def test_engine_jobs_carry_exactly_one_of_spec_or_legacy_argv():
    JobDocument("engine", workflow="design_package", legacy_argv=("--no-banner",))
    JobDocument("engine", workflow="analyze", spec={"mission": {}})
    with pytest.raises(ValueError, match="exactly one"):
        JobDocument("engine", workflow="design_package")
    with pytest.raises(ValueError, match="exactly one"):
        JobDocument("engine", workflow="design_package", spec={}, legacy_argv=("--x",))
    with pytest.raises(ValueError, match="design_package"):
        JobDocument("engine", workflow="analyze", legacy_argv=("--no-banner",))
    with pytest.raises(ValueError):
        JobDocument("engine", workflow="nonsense", legacy_argv=("--x",))
    with pytest.raises(ValueError, match="cannot carry legacy_argv"):
        JobDocument("simulation", legacy_argv=("--x",))


def test_legacy_argv_must_be_expanded_and_inputs_referenced():
    with pytest.raises(ValueError, match="@-expanded"):
        JobDocument("engine", workflow="design_package", legacy_argv=("@case.args",))
    JobDocument("engine", workflow="design_package", legacy_argv=("@",))   # a bare '@' is a value
    ref = InputRef("--frozen-gas-table", "cp.json", "/abs/cp.json", "inputs/aaaaaaaaaaaa-cp.json", H)
    for argv in (("--frozen-gas-table", ref.path), (f"--frozen-gas-table={ref.path}",)):
        JobDocument("engine", workflow="design_package", legacy_argv=argv, inputs=(ref,))
    with pytest.raises(ValueError, match="not referenced"):
        JobDocument("engine", workflow="design_package", legacy_argv=("--frozen-gas-table", "cp.json"),
                    inputs=(ref,))
    with pytest.raises(ValueError, match="need legacy_argv"):
        JobDocument("engine", workflow="analyze", spec={}, argfiles=(ArgfileRef("a", "/a", H),))
    with pytest.raises(ValueError, match="inputs/"):
        InputRef("--frozen-gas-table", "cp.json", "/abs/cp.json", "elsewhere/cp.json", H)
    with pytest.raises(ValueError, match="absolute"):
        JobDocument("engine", workflow="design_package", legacy_argv=("--x",), submit_cwd="rel/dir")


def test_comparison_jobs_and_members():
    JobDocument("comparison", members=({"a": 1}, {"b": 2}))
    with pytest.raises(ValueError, match="two members"):
        JobDocument("comparison", members=({"a": 1},))
    with pytest.raises(ValueError, match="cannot carry members"):
        JobDocument("engine", workflow="analyze", spec={}, members=({"a": 1}, {"b": 2}))


def test_job_document_round_trip_keeps_tuples():
    job = JobDocument("engine", workflow="design_package", legacy_argv=("--no-banner", "--thrust", "1"),
                      argfiles=(ArgfileRef("case.args", "/abs/case.args", H),), submit_cwd="/abs",
                      label="x")
    again = JobDocument.from_dict(json.loads(json.dumps(job.to_dict())))
    assert again == job and isinstance(again.legacy_argv, tuple)


# --------------------------------------------------------------------------- #
# stages and the manifest                                                       #
# --------------------------------------------------------------------------- #

def test_stage_error_rules():
    StageRecord("S05.contour", "failed", error="contour failed the export gate")
    StageRecord("S05.contour", "blocked")
    StageRecord("S05.contour", "cancelled", error="memory limit 6 GB exceeded")
    with pytest.raises(ValueError, match="must carry an error"):
        StageRecord("S05.contour", "failed")
    for status in ("succeeded", "skipped", "pending"):
        with pytest.raises(ValueError, match="cannot carry an error"):
            StageRecord("S05.contour", status, error="x")
    StageRecord("S11.pump_cad", "pending")       # well-formed future ids need no schema change
    with pytest.raises(ValueError):
        StageRecord("pump_cad", "pending")


def test_run_record_lifecycle_invariants():
    queued = _queued()
    assert not queued.ended and queued.package_status == "in_progress" and queued.hardware_release is False
    with pytest.raises(ValueError, match="ended_at"):
        _queued(ended_at=TS2)
    with pytest.raises(ValueError, match="must carry ended_at"):
        _queued(run_status="failed", stages=())
    with pytest.raises(ValueError, match="pending or running"):
        _queued(run_status="cancelled", ended_at=TS2)
    with pytest.raises(ValueError, match="duplicate"):
        _queued(stages=(StageRecord("S02.resolve", "pending"), StageRecord("S02.resolve", "pending")))
    with pytest.raises(ValueError, match="never a hardware release"):
        _queued(hardware_release=True)
    with pytest.raises(ValueError):
        _queued(run_status="unknown")             # only backfill records may be unknown
    RunRecordV2("bf-0123456789abcdef", "engine", "unknown", origin="backfill", events=None)
    with pytest.raises(ValueError, match="shadows"):
        _queued(extra={"run_status": "x"})
    with pytest.raises(ValueError, match="schema 2"):
        _queued(schema_version="3.0.0")


def test_ended_manifest_on_disk_is_immutable(tmp_path):
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir()
    queued = _queued()
    write_manifest(run_dir, queued)
    ended = end_unstarted(queued, run_status="cancelled")
    write_manifest(run_dir, ended)
    write_manifest(run_dir, ended)                # byte-identical rewrite is harmless
    with pytest.raises(RunRecordImmutableError):
        write_manifest(run_dir, queued)
    with pytest.raises(RunRecordImmutableError):
        ended.evolve(label="late")
    (run_dir / "manifest.json").write_text("{torn", encoding="utf-8")
    with pytest.raises(RunRecordImmutableError, match="cannot verify"):
        write_manifest(run_dir, queued)


def test_backfill_records_may_be_regenerated(tmp_path):
    record = RunRecordV2("bf-0123456789abcdef", "engine", "succeeded", origin="backfill", events=None)
    write_manifest(tmp_path, record, filename=INFERRED_MANIFEST_FILENAME)
    regenerated = RunRecordV2("bf-0123456789abcdef", "engine", "failed", origin="backfill",
                              events=None, error="pump CAD package failed")
    write_manifest(tmp_path, regenerated, filename=INFERRED_MANIFEST_FILENAME)
    assert read_manifest(tmp_path, filename=INFERRED_MANIFEST_FILENAME) == regenerated


# --------------------------------------------------------------------------- #
# ending a run without a worker                                                 #
# --------------------------------------------------------------------------- #

def test_blocked_stages_only_touch_live_stages():
    stages = (StageRecord("S02.resolve", "succeeded", TS, TS2),
              StageRecord("S05.contour", "running", TS2, error="partial note"),
              StageRecord("S14.summary", "pending"))
    assert [(s.id, s.status, s.error) for s in blocked_stages(stages)] == [
        ("S02.resolve", "succeeded", None), ("S05.contour", "blocked", None),
        ("S14.summary", "blocked", None)]


def test_end_unstarted_has_one_shape():
    queued = _queued(warnings=("research applicability",))
    ended = end_unstarted(queued, run_status="failed", error="backend refused",
                          warnings=("dispatcher note",))
    assert ended.ended and ended.ended_at and ended.package_status == "partial"
    assert ended.error == "backend refused"
    assert {s.status for s in ended.stages} == {"blocked"}
    assert ended.warnings == ("research applicability", "dispatcher note")
    with pytest.raises(ValueError, match="not terminal"):
        end_unstarted(queued, run_status="running")
    with pytest.raises(ValueError, match="must carry an error"):
        end_unstarted(queued, run_status="failed")
    with pytest.raises(RunRecordImmutableError):
        end_unstarted(ended, run_status="cancelled")


def test_publish_final_writes_in_the_order_clients_rely_on(tmp_path):
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir()
    queued = _queued()
    write_manifest(run_dir, queued)
    (run_dir / "events.jsonl").write_text(
        json.dumps({"run_id": RUN_ID, "seq": 1, "ts": TS, "type": "stage_started",
                    "stage": "S02.resolve", "payload": {}}) + "\n"
        + '{"run_id": "torn', encoding="utf-8")            # a killed writer's partial line
    final = end_unstarted(queued, run_status="failed", error="worker lost: supervisor exited")
    corrective = [("S02.resolve", {"status": "blocked", "source": "legacy_split", "corrective": True})]
    digest = publish_final(run_dir, final, corrective=corrective)
    events = _events(run_dir)
    assert [(e["seq"], e["type"]) for e in events] == [
        (1, "stage_started"), (2, "stage_finished"), (3, "failed"), (4, "run_finished")]
    assert events[1]["payload"]["corrective"] is True
    assert events[2]["payload"] == {"error": "worker lost: supervisor exited"}
    assert events[3]["payload"] == {"run_status": "failed", "verdict": None, "package_status": "partial"}
    assert digest == _io.sha256_file(run_dir / "manifest.json")[0]
    assert read_manifest(run_dir) == final


def test_publish_final_for_a_cancel_and_refusals(tmp_path):
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir()
    queued = _queued()
    with pytest.raises(ValueError, match="not ended"):
        publish_final(run_dir, queued)
    publish_final(run_dir, end_unstarted(queued, run_status="cancelled"), cancel_reason="user")
    assert [(e["type"], e["payload"]) for e in _events(run_dir)] == [
        ("cancelled", {"reason": "user"}),
        ("run_finished", {"run_status": "cancelled", "verdict": None, "package_status": "partial"}),
    ]


# --------------------------------------------------------------------------- #
# store listing                                                                 #
# --------------------------------------------------------------------------- #

def test_run_ids_are_sorted_and_ignore_strays(tmp_path):
    assert run_ids(tmp_path) == []
    for run_id in ("20261212T153013Z-bbbbbbbbbbbb", "20261212T153012Z-aaaaaaaaaaaa"):
        RunPaths(tmp_path, run_id).create()
    (tmp_path / "runs" / ".hidden").mkdir()
    (tmp_path / "runs" / "notes.txt").write_text("x", encoding="utf-8")
    assert run_ids(tmp_path) == ["20261212T153012Z-aaaaaaaaaaaa", "20261212T153013Z-bbbbbbbbbbbb"]


def test_run_ids_sort_in_submission_order_within_one_second():
    """The dispatcher is FIFO by run id; same-second ids must not sort by their random part."""

    from datetime import datetime, timezone

    from lrekit.service.store import new_run_id

    second = datetime(2026, 12, 12, 15, 30, 12, tzinfo=timezone.utc)
    ids = [new_run_id(second.replace(microsecond=us)) for us in (999_999, 5, 500_000, 0)]
    assert sorted(ids) == [ids[3], ids[1], ids[2], ids[0]]
    assert all(i.startswith("20261212T153012Z-") and len(i.split("-")[1]) == 12 for i in ids)
    burst = [new_run_id() for _ in range(200)]
    assert burst == sorted(burst) or len({b[:22] for b in burst}) < len(burst)  # same-µs ties only
