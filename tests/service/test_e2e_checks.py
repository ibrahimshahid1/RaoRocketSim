"""The e2e driver's run-directory checks (``tests/service/e2e_submit.py``) on synthetic runs.

The slow parity tests rely on ``check_events`` and ``check_artifacts`` to
reject a run with out-of-order stages or untyped/unhashed artifacts; these
fast tests prove the checks actually fail on such runs.  No processes.
"""

from __future__ import annotations

import json

from lrekit.service import manifest as _manifest
from lrekit.service.events import EventSink
from lrekit.service.record import FileRef, RunRecordV2, StageRecord, write_manifest
from lrekit.service.stage_ids import LEGACY_RUNNER_STAGES
from tests.service.e2e_submit import _cancelled_stage_problems, check_artifacts, check_events

RUN_ID = "20261212T153012Z-0123456789ab"
TS = "2026-12-12T15:30:12.123456Z"
TS2 = "2026-12-12T15:31:00.000000Z"


def _write_events(run_dir, stages, *, finish=True, tail="run_finished"):
    sink = EventSink(run_dir / "events.jsonl", RUN_ID)
    try:
        for stage in stages:
            sink.emit("stage_started", stage=stage)
            if finish:
                sink.emit("stage_finished", stage=stage, payload={"status": "succeeded"})
        if tail == "run_finished":
            sink.emit("run_finished", payload={"run_status": "succeeded", "verdict": None,
                                               "package_status": "complete"})
    finally:
        sink.close()


def _write_run(run_dir, files):
    run_dir.mkdir()
    out = run_dir / "out"
    for rel, data in files.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)
    artifacts = tuple(_manifest.classify(out, produced_at_run=True)) if files else ()
    record = RunRecordV2(
        run_id=RUN_ID, job_kind="engine", run_status="succeeded", workflow="design_package",
        created_at=TS, started_at=TS, ended_at=TS2, submitted_job=FileRef("job.json", "a" * 64),
        stages=tuple(StageRecord(s, "succeeded", source="legacy_split") for s in LEGACY_RUNNER_STAGES),
        artifacts=artifacts, package_status="complete", exit_code=0,
    )
    write_manifest(run_dir, record)
    return record


def test_check_events_accepts_a_well_formed_log(tmp_path):
    _write_events(tmp_path, ["S02.resolve", "S04.performance", "S05.contour"])
    summary, problems = check_events(tmp_path)
    assert problems == []
    assert summary["stage_started"] == ["S02.resolve", "S04.performance", "S05.contour"]
    assert summary["by_type"] == {"run_finished": 1, "stage_finished": 3, "stage_started": 3}
    assert summary["last_seq"] == summary["count"] == 7 and summary["seq_gaps"] == 0


def test_check_events_rejects_backwards_stages_and_a_missing_run_finished(tmp_path):
    _write_events(tmp_path, ["S05.contour", "S04.performance"], finish=False, tail=None)
    _summary, problems = check_events(tmp_path)
    text = " | ".join(problems)
    assert "out of legacy order" in text
    assert "never finished" in text
    assert "run_finished" in text


def test_check_events_reports_a_corrupt_log(tmp_path):
    (tmp_path / "events.jsonl").write_text("not json\n", encoding="utf-8")
    _summary, problems = check_events(tmp_path)
    assert problems and "unreadable" in problems[0]


def test_check_artifacts_verifies_types_hashes_and_coverage(tmp_path):
    run_dir = tmp_path / RUN_ID
    _write_run(run_dir, {"contour.csv": b"x,y\n0,1\n", "pintle/pintle_tip.step": b"ISO-10303-21;\n"})
    summary, problems = check_artifacts(run_dir)
    assert problems == []
    assert summary["count"] == summary["files_in_out"] == summary["sha256_verified"] == 2
    assert summary["other_role"] == 0


def test_check_artifacts_catches_tampered_and_unrecorded_files(tmp_path):
    run_dir = tmp_path / RUN_ID
    _write_run(run_dir, {"contour.csv": b"x,y\n0,1\n"})
    (run_dir / "out" / "contour.csv").write_bytes(b"x,y\n0,2\n")     # same size, new bytes
    (run_dir / "out" / "late.png").write_bytes(b"\x89PNG")           # never classified
    summary, problems = check_artifacts(run_dir)
    text = " | ".join(problems)
    assert "sha256 does not match" in text
    assert "late.png" in text
    assert summary["sha256_verified"] == 0
    doc = json.loads((run_dir / "manifest.json").read_text())
    assert doc["artifacts"][0]["path"] == "contour.csv"


def _split(statuses):
    return [StageRecord(s, statuses.get(s, "succeeded"), source="legacy_split",
                        error="boom" if statuses.get(s) == "failed" else None)
            for s in LEGACY_RUNNER_STAGES]


def test_cancelled_stage_rule_accepts_the_boundary_or_the_next_stage():
    later = {s: "blocked" for s in LEGACY_RUNNER_STAGES[LEGACY_RUNNER_STAGES.index("S05.contour") + 1:]}
    split = _split({**later, "S05.contour": "cancelled"})
    assert _cancelled_stage_problems(split, "S04.performance") == []   # crossed into S05 first
    assert _cancelled_stage_problems(split, "S05.contour") == []
    assert "precedes the boundary" in _cancelled_stage_problems(split, "S07.cooling")[0]


def test_cancelled_stage_rule_rejects_bad_splits():
    assert "exactly one" in _cancelled_stage_problems(_split({}), None)[0]
    two = _split({"S05.contour": "cancelled", "S07.cooling": "cancelled"})
    assert "exactly one" in _cancelled_stage_problems(two, None)[0]
    ran_on = _split({"S05.contour": "cancelled"})                      # later stages "succeeded"
    assert any("after the cancelled stage" in p for p in _cancelled_stage_problems(ran_on, None))
    blocked_before = _split({"S04.performance": "blocked", "S05.contour": "cancelled",
                             **{s: "blocked" for s in LEGACY_RUNNER_STAGES[5:]}})
    assert any("before the cancelled stage" in p for p in _cancelled_stage_problems(blocked_before, None))
