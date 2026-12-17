"""Worker supervisor and job host (IBR-50, plan §1.6 "Isolation", §3 Step 1, §4).

Fast tests run ``worker.supervise`` in-process against a *fake job host*: a
tiny stdlib script substituted for ``python -m lrekit.service.worker --exec``
that writes events, ``out/`` files and ``outcome.json`` the way the real job
host does, or dies, or ignores signals.  The collaborators other modules
provide (EventSink, CancelToken, provenance collection, the classifier,
sub-assembly resolution, process probes, the local admission queue) are
replaced by small fakes, so these tests pin the supervisor's own logic:
start checks, provenance comparison, enforcement, escalation, finalisation
and the order of writes.

``slow`` tests run real processes with the real collaborators and skip
while any of them is still an M1 stub.
"""

from __future__ import annotations

import inspect
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import lrekit
from lrekit.service import _io, _proc, worker
from lrekit.service import cancel as cancel_module
from lrekit.service import events as events_module
from lrekit.service import legacy as legacy_module
from lrekit.service import manifest as manifest_module
from lrekit.service import provenance as provenance_module
from lrekit.service import subassemblies as subassemblies_module
from lrekit.service.backends import local as local_module
from lrekit.service.backends.base import BackendHandle, ResourceRequest
from lrekit.service.cancel import CancelledError, CancelRequest
from lrekit.service.events import Event
from lrekit.service.legacy import LegacyOutcome
from lrekit.service.manifest import ArtifactRecord
from lrekit.service.provenance import PROVENANCE_PACKAGES, Provenance
from lrekit.service.record import (
    BackendInfo,
    FileRef,
    JobDocument,
    ProvenanceRef,
    RunRecordV2,
    StageRecord,
    read_manifest,
    write_manifest,
)
from lrekit.service.stage_ids import LEGACY_RUNNER_STAGES
from lrekit.service.store import RunPaths, canonical_path, new_run_id
from lrekit.service.subassemblies import SUBASSEMBLIES, SubassemblyMembership

SRC = Path(lrekit.__file__).resolve().parent.parent
TS = "2026-12-12T15:30:12.123456Z"
GIB = 1024 ** 3


def _provenance(**changes) -> Provenance:
    base = dict(python="3.12.14", platform="macOS-15-arm64", arch="arm64", lrekit_version="0.1.1",
                lrekit_path=str(canonical_path(SRC / "lrekit")),
                packages={name: None for name in PROVENANCE_PACKAGES},
                git_sha="391385c" + "0" * 33, git_dirty=False, branch="ibr-50")
    base.update(changes)
    return Provenance(**base)


# --------------------------------------------------------------------------- #
# Fakes                                                                         #
# --------------------------------------------------------------------------- #

def _last_seq(path: Path) -> int:
    if not path.exists():
        return 0
    seq = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            seq = json.loads(line)["seq"]
    return seq


class FileSink:
    """EventSink stand-in: real ``Event`` lines, continuing the file's seq."""

    def __init__(self, path, run_id, *, start_seq=None):
        self.path, self.run_id = Path(path), run_id
        self.seq = _last_seq(self.path) if start_seq is None else start_seq

    def emit(self, type, *, stage=None, payload=None):
        self.seq += 1
        event = Event(self.run_id, self.seq, _io.utc_now_iso(), type, stage, payload or {})
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(event.to_json_line())
        return event

    def heartbeat_forever(self, stop, interval=10.0):
        stop.wait()

    def close(self):
        pass


def fake_read_events(path, since_seq=0, *, follow=False, poll_s=0.25, drain_grace_s=2.0):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            event = Event.from_json_line(line)
            if event.seq > since_seq:
                yield event


class FakeToken:
    """CancelToken stand-in over the real CANCEL file format."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "CANCEL"

    def read(self):
        if not self.path.exists():
            return None
        return CancelRequest.from_dict(json.loads(self.path.read_text(encoding="utf-8")))

    def request(self, *, hard=False, reason="user", detail=None, requested_by="api"):
        current = self.read()
        new = (current.escalate(hard=hard) if current is not None
               else CancelRequest(_io.utc_now_iso(), hard, reason, detail, requested_by))
        _io.atomic_write_json(self.path, new.to_dict())
        return new

    @property
    def cancelled(self):
        return self.path.exists()

    installed: list = []

    def install_sigterm_handler(self):
        FakeToken.installed.append(self)
        return signal.getsignal(signal.SIGTERM)

    def check(self, stage=None):
        request = self.read()
        if request is not None:
            raise CancelledError("cancel_file", stage, request.reason)


def fake_classify(out_dir, *, produced_at_run=True, partial_stages=()):
    records = []
    for path in sorted(p for p in Path(out_dir).rglob("*") if p.is_file()):
        rel = path.relative_to(out_dir).as_posix()
        digest, size = _io.sha256_file(path)
        role, stage = {"summary.json": ("report", "S14.summary"),
                       "contour.csv": ("table", "S05.contour")}.get(rel, ("other", None))
        records.append(ArtifactRecord("sha256:" + digest, rel, size, role, path.suffix[1:] or "bin",
                                      stage=stage,
                                      status="partial" if stage in partial_stages else "complete"))
    return records


class Fakes:
    def __init__(self) -> None:
        self.provenance = _provenance()
        self.dead: set[int] = set()
        self.footprint = lambda pid: 0
        self.released: list[tuple] = []
        self.dispatched: list[tuple] = []
        self.killed: list[tuple] = []


@pytest.fixture
def fakes(monkeypatch):
    f = Fakes()
    monkeypatch.setattr(events_module, "EventSink", FileSink)
    monkeypatch.setattr(events_module, "read_events", fake_read_events)
    monkeypatch.setattr(cancel_module, "CancelToken", FakeToken)
    monkeypatch.setattr(provenance_module, "collect_provenance", lambda repo_root=None: f.provenance)

    def write_provenance(run_dir, provenance=None, *, filename="provenance.json"):
        provenance = provenance or f.provenance
        return _io.atomic_write_json(Path(run_dir) / filename, provenance.to_dict()), provenance.software_id

    monkeypatch.setattr(provenance_module, "write_provenance", write_provenance)
    monkeypatch.setattr(manifest_module, "classify", fake_classify)
    monkeypatch.setattr(subassemblies_module, "resolve_membership",
                        lambda definition, artifacts, *, summary=None:
                        SubassemblyMembership(definition.key, definition.label))
    monkeypatch.setattr(_proc, "pid_alive", lambda pid, pgid=None: pid not in f.dead)
    monkeypatch.setattr(_proc, "tree_footprint_bytes", lambda pid: f.footprint(pid))

    def kill_tree(root, sig):
        f.killed.append((root, sig))
        os.kill(root, sig)
        return [root]

    monkeypatch.setattr(_proc, "kill_tree", kill_tree)
    monkeypatch.setattr(local_module, "release_reservation", lambda store, run_id: f.released.append((store, run_id)))
    monkeypatch.setattr(local_module, "dispatch_pending", lambda store=None, **kw: f.dispatched.append((store,)))
    monkeypatch.setattr(worker, "MONITOR_INTERVAL_S", 0.05)
    monkeypatch.delenv("LREKIT_TIE_TO_PID", raising=False)
    monkeypatch.delenv("LREKIT_KILL_GRACE_S", raising=False)
    return f


FAKE_HOST = textwrap.dedent(r"""
    import json, os, signal, sys, time
    from datetime import datetime, timezone

    run_dir, scenario = sys.argv[1], sys.argv[2]
    run_id = os.path.basename(run_dir)
    seq = [0]

    def now():
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def emit(type_, stage=None, **payload):
        seq[0] += 1
        with open(os.path.join(run_dir, "events.jsonl"), "a") as handle:
            handle.write(json.dumps({"run_id": run_id, "seq": seq[0], "ts": now(), "type": type_,
                                     "stage": stage, "payload": payload}) + "\n")

    def outcome(**changes):
        doc = dict(exit_code=None, duration_s=0.1, summary_present=False, exception=None,
                   cancelled=False, cancel_trigger=None, stages_seen=[], last_stage=None,
                   hint_stage=None, failed_stage=None, error=None)
        doc.update(changes)
        with open(os.path.join(run_dir, "outcome.json"), "w") as handle:
            json.dump(doc, handle)

    def out(name, text):
        with open(os.path.join(run_dir, "out", name), "w") as handle:
            handle.write(text)

    with open(os.path.join(run_dir, "host_env.json"), "w") as handle:
        json.dump({"cwd": os.getcwd(), "stdin_isatty": sys.stdin.isatty(),
                   **{k: os.environ.get(k) for k in ("MPLBACKEND", "NO_COLOR", "PYTHONUNBUFFERED",
                                                     "LREKIT_EXPECTED_LREKIT_PATH", "PYTHONPATH")}},
                  handle)
    emit("stage_started", "S02.resolve")
    emit("stage_finished", "S02.resolve", status="succeeded", source="legacy_split", provisional=True)
    emit("stage_started", "S05.contour")
    out("contour.csv", "x,r\n0,1\n")

    if scenario == "success":
        out("summary.json", json.dumps({"backend": "jax", "Rt": 0.02, "wall_geometry": {}}))
        emit("stage_finished", "S05.contour", status="succeeded", source="legacy_split", provisional=True)
        emit("stage_started", "S14.summary")
        outcome(exit_code=0, summary_present=True,
                stages_seen=["S02.resolve", "S05.contour", "S14.summary"], last_stage="S14.summary")
    elif scenario == "fail2":
        line = "    contour failed the export gate; no contour or CAD artifacts were written."
        emit("log", "S05.contour", stream="stdout", line=line)
        outcome(exit_code=2, stages_seen=["S02.resolve", "S05.contour"], last_stage="S05.contour",
                hint_stage="S05.contour", failed_stage="S05.contour", error=line.strip())
    elif scenario == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    elif scenario == "sigterm_aware":
        def on_term(signum, frame):
            outcome(cancelled=True, cancel_trigger="sigterm", stages_seen=["S02.resolve", "S05.contour"],
                    last_stage="S05.contour", failed_stage="S05.contour")
            os._exit(0)
        signal.signal(signal.SIGTERM, on_term)
        open(os.path.join(run_dir, "ready"), "w").close()
        deadline = time.time() + 30
        while time.time() < deadline:
            time.sleep(0.02)
        outcome(exit_code=0, stages_seen=["S02.resolve", "S05.contour"], last_stage="S05.contour")
    elif scenario == "linger":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        out("summary.json", json.dumps({"backend": "jax", "Rt": 0.02, "wall_geometry": {}}))
        outcome(exit_code=0, summary_present=True,
                stages_seen=["S02.resolve", "S05.contour", "S14.summary"], last_stage="S14.summary")
        time.sleep(60)                       # a hung interpreter shutdown
    elif scenario == "deaf":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)       # a native call that never returns
        open(os.path.join(run_dir, "ready"), "w").close()
        time.sleep(60)
    elif scenario == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with open(os.path.join(run_dir, ".CANCEL.tmp"), "w") as handle:
            json.dump({"requested_at": now(), "hard": False, "reason": "user", "detail": None,
                       "requested_by": "api"}, handle)
        os.replace(os.path.join(run_dir, ".CANCEL.tmp"), os.path.join(run_dir, "CANCEL"))
        time.sleep(60)
    sys.exit(0)
""")


def _use_fake_host(monkeypatch, scenario: str) -> None:
    monkeypatch.setattr(worker, "_job_host_command",
                        lambda run_dir: [sys.executable, "-c", FAKE_HOST, str(run_dir), scenario])


def _no_host(monkeypatch) -> None:
    def refuse(run_dir):
        raise AssertionError("the job host must not be started")

    monkeypatch.setattr(worker, "_job_host_command", refuse)


def make_run(store: Path, fakes: Fakes, *, argv=("--no-banner", "--pc", "3e6"),
             resources: ResourceRequest | None = None, native_id: str | None = None,
             run_status: str = "queued") -> RunPaths:
    paths = RunPaths(store, new_run_id()).create()
    job = JobDocument("engine", workflow="design_package", legacy_argv=tuple(argv))
    job_sha = _io.atomic_write_json(paths.job, job.to_dict())
    prov_sha = _io.atomic_write_json(paths.provenance, fakes.provenance.to_dict())
    record = RunRecordV2(
        paths.run_id, "engine", run_status, workflow="design_package", created_at=TS,
        started_at=TS if run_status == "running" else None,
        submitted_job=FileRef("job.json", job_sha),
        stages=tuple(StageRecord(s, "pending", source="legacy_split") for s in LEGACY_RUNNER_STAGES),
        provenance=ProvenanceRef("provenance.json", prov_sha, fakes.provenance.software_id),
        backend=BackendInfo("local", resources=resources or ResourceRequest(mem_gb=2.0, walltime_s=600)),
    )
    write_manifest(paths.root, record)
    handle = BackendHandle("local", native_id or str(os.getpid()), paths.run_id, str(paths.root), TS,
                           {"pgid": os.getpgrp(), "host": "test"})
    _io.atomic_write_json(paths.backend, handle.to_dict())
    return paths


def _events(paths: RunPaths) -> list[Event]:
    return list(fake_read_events(paths.events)) if paths.events.exists() else []


def _stages(record: RunRecordV2) -> dict[str, StageRecord]:
    return {s.id: s for s in record.stages}


# --------------------------------------------------------------------------- #
# supervise: full runs against the fake job host                                #
# --------------------------------------------------------------------------- #

def test_supervise_success_finalises_in_order(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "success")
    paths = make_run(tmp_path, fakes)
    assert worker.supervise(paths.root) == worker.EXIT_SUCCEEDED

    record = read_manifest(paths.root)
    assert (record.run_status, record.package_status, record.exit_code, record.error) == (
        "succeeded", "complete", 0, None)
    assert record.started_at and record.ended_at
    assert record.backend.native_id == str(os.getpid())
    assert record.backend.extra["pgid"] == os.getpgrp() and record.backend.state == "succeeded"
    assert record.package_kind == "legacy_runner_outputs" and record.applicability == "supported"
    stages = _stages(record)
    assert [s.id for s in record.stages] == list(LEGACY_RUNNER_STAGES)
    assert {k for k, s in stages.items() if s.status == "succeeded"} == {
        "S02.resolve", "S03.thermo", "S04.performance", "S05.contour", "S11.wall_cad", "S14.summary"}
    assert stages["S05.contour"].summary_keys == ("backend",)
    assert [a.path for a in record.artifacts] == ["contour.csv", "summary.json"]
    assert [m.key for m in record.subassemblies] == list(SUBASSEMBLIES)

    events = _events(paths)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    types = [e.type for e in events]
    assert types[-1] == "run_finished" and "failed" not in types
    assert events[-1].payload["run_status"] == "succeeded"
    assert events[-1].payload["package_status"] == "complete"
    corrective = {e.stage: e.payload for e in events if e.payload.get("corrective")}
    assert "S05.contour" not in corrective                 # the bridge already said succeeded
    assert corrective["S14.summary"]["status"] == "succeeded"
    assert corrective["S03.thermo"]["status"] == "succeeded"
    assert corrective["S08.injector"]["status"] == "skipped"
    artifact_events = [e for e in events if e.type == "artifact"]
    assert [e.payload["path"] for e in artifact_events] == ["contour.csv", "summary.json"]
    assert types.index("artifact") > max(i for i, e in enumerate(events) if e.payload.get("corrective"))

    env = json.loads((paths.root / "host_env.json").read_text(encoding="utf-8"))
    assert env["cwd"] == str(paths.root) and env["stdin_isatty"] is False
    assert (env["MPLBACKEND"], env["NO_COLOR"], env["PYTHONUNBUFFERED"]) == ("Agg", "1", "1")
    assert env["LREKIT_EXPECTED_LREKIT_PATH"] == fakes.provenance.lrekit_path
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(SRC)
    assert fakes.released == [(paths.store, paths.run_id)] and len(fakes.dispatched) == 1


def test_supervise_handled_failure(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "fail2")
    paths = make_run(tmp_path, fakes)
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    record = read_manifest(paths.root)
    message = "contour failed the export gate; no contour or CAD artifacts were written."
    assert (record.run_status, record.package_status, record.exit_code, record.error) == (
        "failed", "partial", 2, message)
    stages = _stages(record)
    assert stages["S05.contour"].status == "failed" and stages["S05.contour"].error == message
    assert stages["S07.wall_sizing"].status == "blocked"
    assert all(a.status == "complete" for a in record.artifacts)       # no cancel, no kill
    events = _events(paths)
    assert [e.type for e in events[-2:]] == ["failed", "run_finished"]
    assert events[-2].payload["error"] == message and events[-2].stage == "S05.contour"


def test_supervise_job_host_killed_without_outcome(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "sigkill")
    paths = make_run(tmp_path, fakes)
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    record = read_manifest(paths.root)
    assert record.error == "job host killed by SIGKILL (likely out of memory) in S05.contour"
    assert record.exit_code is None
    assert _stages(record)["S05.contour"].status == "failed"
    contour = next(a for a in record.artifacts if a.path == "contour.csv")
    assert contour.status == "partial"                                 # in flight when killed


def test_supervise_memory_breach_cancels_hard_and_fails_with_the_detail(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "sigterm_aware")
    paths = make_run(tmp_path, fakes)
    fakes.footprint = lambda pid: 100 * GIB if (paths.root / "ready").exists() else 0
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    detail = "memory limit 2 GB exceeded (footprint 100.0 GB) in S05.contour"
    request = FakeToken(paths.root).read()
    assert (request.reason, request.hard, request.requested_by, request.detail) == (
        "memory", True, "supervisor", detail)
    record = read_manifest(paths.root)
    assert (record.run_status, record.error) == ("failed", detail)
    stage = _stages(record)["S05.contour"]
    assert (stage.status, stage.error) == ("failed", detail)
    assert next(a for a in record.artifacts if a.path == "contour.csv").status == "partial"


def test_supervise_memory_breach_kills_a_deaf_job_host_after_the_short_grace(tmp_path, fakes, monkeypatch):
    """Review 2026-12-13: memory must not wait the 10 s kill grace (RSS keeps growing)."""

    _use_fake_host(monkeypatch, "deaf")
    paths = make_run(tmp_path, fakes)                      # 2 GB limit, 10 s kill grace
    fakes.footprint = lambda pid: int(2.1 * GIB) if (paths.root / "ready").exists() else 0
    started = time.monotonic()
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    elapsed = time.monotonic() - started
    assert worker.MEMORY_KILL_GRACE_S <= elapsed < worker.SUPERVISOR_KILL_GRACE_S - 2
    assert fakes.killed and fakes.killed[0][1] == signal.SIGKILL
    record = read_manifest(paths.root)
    assert record.error == "memory limit 2 GB exceeded (footprint 2.1 GB) in S05.contour"


def test_supervise_memory_past_the_hard_ceiling_is_killed_at_once(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "deaf")
    monkeypatch.setattr(worker, "MEMORY_KILL_GRACE_S", 30.0)   # only the ceiling can end it fast
    paths = make_run(tmp_path, fakes)
    fakes.footprint = lambda pid: int(2.3 * GIB) if (paths.root / "ready").exists() else 0
    started = time.monotonic()
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    assert time.monotonic() - started < 8
    assert fakes.killed and fakes.killed[0][1] == signal.SIGKILL
    assert read_manifest(paths.root).error.startswith("memory limit 2 GB exceeded (footprint 2.3 GB)")


def test_supervise_records_the_job_host_identity(tmp_path, fakes, monkeypatch):
    """``LocalBackend.status`` kills an orphan only when it is this recorded process."""

    _use_fake_host(monkeypatch, "success")
    paths = make_run(tmp_path, fakes)
    assert worker.supervise(paths.root) == worker.EXIT_SUCCEEDED
    entry = read_manifest(paths.root).backend.extra[local_module.JOB_HOST_EXTRA_KEY]
    assert isinstance(entry["pid"], int) and entry["pid"] > 1 and entry["pid"] != os.getpid()
    assert isinstance(entry["start"], str) and entry["start"]


def test_supervise_walltime_breach(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "sigterm_aware")
    paths = make_run(tmp_path, fakes, resources=ResourceRequest(mem_gb=2.0, walltime_s=1))

    def broken_probe(pid):
        raise NotImplementedError("M1 stub")

    fakes.footprint = broken_probe                 # a broken memory probe must not disable walltime
    started = time.monotonic()
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    assert time.monotonic() - started < 10
    record = read_manifest(paths.root)
    assert record.error == "walltime limit 1 s exceeded in S05.contour"
    assert FakeToken(paths.root).read().reason == "walltime"


def test_supervise_escalates_an_unhonoured_soft_cancel_to_sigkill(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "stubborn")
    monkeypatch.setattr(worker, "SOFT_CANCEL_ESCALATE_S", 0.3)
    monkeypatch.setenv("LREKIT_KILL_GRACE_S", "0.3")
    paths = make_run(tmp_path, fakes)
    started = time.monotonic()
    assert worker.supervise(paths.root) == worker.EXIT_CANCELLED
    assert time.monotonic() - started < 15
    request = FakeToken(paths.root).read()
    assert request.hard and request.reason == "user" and request.requested_by == "api"   # first kept
    assert fakes.killed and fakes.killed[0][1] == signal.SIGKILL
    record = read_manifest(paths.root)
    assert (record.run_status, record.error, record.package_status) == ("cancelled", None, "partial")
    assert _stages(record)["S05.contour"].status == "cancelled"
    assert [e.type for e in _events(paths)[-2:]] == ["cancelled", "run_finished"]


def test_supervise_kills_a_job_host_that_lingers_after_its_outcome(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "linger")
    monkeypatch.setenv("LREKIT_KILL_GRACE_S", "0.3")
    paths = make_run(tmp_path, fakes)
    started = time.monotonic()
    assert worker.supervise(paths.root) == worker.EXIT_SUCCEEDED
    assert time.monotonic() - started < 15
    assert fakes.killed and fakes.killed[0][1] == signal.SIGKILL
    record = read_manifest(paths.root)
    assert (record.run_status, record.exit_code, record.package_status) == ("succeeded", 0, "complete")
    assert all(a.status == "complete" for a in record.artifacts)


# --------------------------------------------------------------------------- #
# supervise: start checks                                                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("case", ["running", "foreign_backend", "no_backend_json"])
def test_supervise_refuses_without_writing_anything(tmp_path, fakes, monkeypatch, case):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes, run_status="running" if case == "running" else "queued",
                     native_id="1" if case == "foreign_backend" else None)
    if case == "no_backend_json":
        paths.backend.unlink()
    before = paths.manifest.read_bytes()
    assert worker.supervise(paths.root) == worker.EXIT_INVALID_JOB
    assert paths.manifest.read_bytes() == before
    assert not paths.events.exists()
    assert fakes.released == [] and fakes.dispatched == []


def test_supervise_ends_a_run_cancelled_before_start(tmp_path, fakes, monkeypatch):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes)
    FakeToken(paths.root).request(reason="user")
    assert worker.supervise(paths.root) == worker.EXIT_CANCELLED
    record = read_manifest(paths.root)
    assert (record.run_status, record.package_status, record.error) == ("cancelled", "partial", None)
    assert record.started_at is None and record.ended_at
    assert all(s.status == "blocked" for s in record.stages)
    assert [e.type for e in _events(paths)] == ["cancelled", "run_finished"]
    assert fakes.released == [(paths.store, paths.run_id)]


def test_supervise_memory_request_before_start_ends_failed(tmp_path, fakes, monkeypatch):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes)
    FakeToken(paths.root).request(hard=True, reason="submitter_lost", detail="submitter 7 exited",
                                  requested_by="supervisor")
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    assert read_manifest(paths.root).error == "submitter 7 exited"


def test_supervise_invalid_job_json(tmp_path, fakes, monkeypatch):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes)
    paths.job.write_text("{not json", encoding="utf-8")
    assert worker.supervise(paths.root) == worker.EXIT_INVALID_JOB
    record = read_manifest(paths.root)
    assert record.run_status == "failed" and record.error.startswith("invalid job.json: ")
    assert [e.type for e in _events(paths)] == ["failed", "run_finished"]


def test_supervise_dead_tied_submitter(tmp_path, fakes, monkeypatch):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes)
    monkeypatch.setenv("LREKIT_TIE_TO_PID", "424242")
    fakes.dead.add(424242)
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    record = read_manifest(paths.root)
    assert record.error == "submitter 424242 exited before the run started"
    assert record.backend.extra["tie_to_pid"] == 424242


def test_supervise_fatal_provenance_difference(tmp_path, fakes, monkeypatch):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes)
    submitted = fakes.provenance
    fakes.provenance = _provenance(lrekit_path="/elsewhere/src/lrekit")
    assert worker.supervise(paths.root) == worker.EXIT_INVALID_JOB
    record = read_manifest(paths.root)
    assert record.error == (f"worker imports lrekit from /elsewhere/src/lrekit, the job was "
                            f"submitted from {submitted.lrekit_path}")
    assert not paths.worker_provenance.exists()


def test_supervise_records_a_non_fatal_provenance_difference(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "success")
    paths = make_run(tmp_path, fakes)
    submitted_ref = read_manifest(paths.root).provenance
    fakes.provenance = _provenance(branch="other", git_dirty=True, diff_sha256="b" * 64)
    assert worker.supervise(paths.root) == worker.EXIT_SUCCEEDED
    record = read_manifest(paths.root)
    assert record.provenance.path == "worker_provenance.json"
    assert record.provenance.software_id == fakes.provenance.software_id
    assert record.submitted_provenance == submitted_ref
    assert record.warnings == ("code or environment changed between submit and worker start: "
                               "git_dirty, diff_sha256, branch",)
    assert Provenance.from_dict(json.loads(paths.worker_provenance.read_text())) == fakes.provenance


def test_supervise_writes_a_missing_provenance_json(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "success")
    paths = make_run(tmp_path, fakes)
    paths.provenance.unlink()
    assert worker.supervise(paths.root) == worker.EXIT_SUCCEEDED
    record = read_manifest(paths.root)
    assert paths.provenance.exists() and record.provenance.path == "provenance.json"
    assert any("provenance.json was missing" in w for w in record.warnings)


def test_supervise_error_still_ends_the_run(tmp_path, fakes, monkeypatch):
    _use_fake_host(monkeypatch, "success")
    paths = make_run(tmp_path, fakes)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(legacy_module, "split_stages", boom)
    assert worker.supervise(paths.root) == worker.EXIT_FAILED
    record = read_manifest(paths.root)
    assert (record.run_status, record.error) == ("failed", "supervisor error: RuntimeError: boom")
    assert all(s.status not in ("pending", "running") for s in record.stages)
    assert _events(paths)[-1].type == "run_finished"


def test_supervise_restores_signal_handlers(tmp_path, fakes, monkeypatch):
    _no_host(monkeypatch)
    paths = make_run(tmp_path, fakes)
    FakeToken(paths.root).request()
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    worker.supervise(paths.root)
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


def test_supervise_requires_a_store_run_directory(tmp_path):
    (tmp_path / "elsewhere" / "20261212T153012Z-0123456789ab").mkdir(parents=True)
    assert worker.supervise(tmp_path / "elsewhere" / "20261212T153012Z-0123456789ab") == (
        worker.EXIT_INVALID_JOB)


def test_reclaim_worker_group_rechecks_member_identity(monkeypatch):
    leader, current, departed, reused = 401, 402, 403, 404
    gone = iter(("first start", "reused start"))
    signals = []
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: leader)
        patch.setattr(os, "getpgrp", lambda: leader)
        patch.setattr(os, "getsid", lambda pid: leader)
        patch.setattr(os, "kill", lambda pid, sig: signals.append((pid, sig)))
        patch.setattr(_proc, "group_pids", lambda pgid: [leader, current, departed, reused])
        patch.setattr(_proc, "pid_alive", lambda pid, *, pgid: pgid == leader and pid != departed)
        patch.setattr(_proc, "process_start", lambda pid: next(gone) if pid == reused else str(pid))
        worker._Supervisor._reclaim_worker_group()
    assert signals == [(current, signal.SIGKILL)]


# --------------------------------------------------------------------------- #
# execute (job host), in-process                                                #
# --------------------------------------------------------------------------- #

@pytest.fixture
def host(tmp_path, fakes, monkeypatch):
    paths = make_run(tmp_path, fakes)
    monkeypatch.setenv("LREKIT_EXPECTED_LREKIT_PATH", fakes.provenance.lrekit_path)
    calls: dict[str, object] = {}
    monkeypatch.setattr(worker, "prepare_process", lambda run_dir: calls.setdefault("prepared", run_dir))
    return paths, calls


def _outcome(paths: RunPaths) -> LegacyOutcome:
    return LegacyOutcome.from_dict(json.loads(paths.outcome.read_text(encoding="utf-8")))


def test_execute_runs_the_legacy_adapter_and_writes_the_outcome(host, monkeypatch):
    paths, calls = host
    expected = LegacyOutcome(exit_code=0, duration_s=1.5, summary_present=True,
                             stages_seen=("S02.resolve",), last_stage="S02.resolve")

    def run_legacy(job, run_paths, *, sink, cancel):
        calls["argv"] = job.legacy_argv
        calls["paths"] = run_paths
        calls["token"] = cancel
        return expected

    monkeypatch.setattr(legacy_module, "run_legacy", run_legacy)
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGUSR1)
    assert worker.execute(paths.root) == 0
    assert _outcome(paths) == expected
    assert calls["prepared"] == paths.root and calls["paths"] == paths
    assert calls["argv"] == ("--no-banner", "--pc", "3e6")
    assert isinstance(calls["token"], FakeToken)
    assert FakeToken.installed[-1] is calls["token"]        # the recording handler's token is armed
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGUSR1)) == before


def test_execute_refuses_a_different_lrekit(host, monkeypatch):
    paths, calls = host
    monkeypatch.setenv("LREKIT_EXPECTED_LREKIT_PATH", "/elsewhere/src/lrekit")
    assert worker.execute(paths.root) == worker.EXIT_INVALID_JOB
    outcome = _outcome(paths)
    assert outcome.exception == f"lrekit imported from {canonical_path(SRC / 'lrekit')}, expected /elsewhere/src/lrekit"
    assert "prepared" not in calls


def test_execute_refuses_unimplemented_job_kinds_before_importing_jax(host):
    paths, calls = host
    _io.atomic_write_json(paths.job, JobDocument("engine", workflow="analyze",
                                                 spec={"mission": {"thrust": "13 kN"}}).to_dict())
    assert worker.execute(paths.root) == 0
    outcome = _outcome(paths)
    assert outcome.exception.startswith("job kind not implemented in M1: job_kind 'engine' workflow 'analyze'")
    assert outcome.error == outcome.exception and "prepared" not in calls


def test_execute_records_adapter_and_preparation_errors(host, monkeypatch):
    paths, calls = host

    def broken(job, run_paths, *, sink, cancel):
        raise RuntimeError("adapter defect")

    monkeypatch.setattr(legacy_module, "run_legacy", broken)
    assert worker.execute(paths.root) == 0
    assert _outcome(paths).exception == "job host error: RuntimeError: adapter defect"

    def no_jax(run_dir):
        raise ImportError("No module named 'jax'")

    monkeypatch.setattr(worker, "prepare_process", no_jax)
    assert worker.execute(paths.root) == 0
    assert _outcome(paths).error == "could not prepare the job process: ImportError: No module named 'jax'"


def test_execute_stops_before_the_runner_when_cancelled_during_the_import(host, monkeypatch):
    paths, calls = host

    def prepare(run_dir):
        FakeToken(run_dir).request(reason="user")          # api.cancel while JAX imports

    def run_legacy(job, run_paths, *, sink, cancel):
        raise AssertionError("the runner must not start")

    monkeypatch.setattr(worker, "prepare_process", prepare)
    monkeypatch.setattr(legacy_module, "run_legacy", run_legacy)
    assert worker.execute(paths.root) == 0
    outcome = _outcome(paths)
    assert outcome.cancelled and outcome.cancel_trigger == "cancel_file"
    requested = [e for e in _events(paths) if e.type == "cancel_requested"]
    assert [e.payload for e in requested] == [{"hard": False, "reason": "user", "trigger": "cancel_file"}]


def test_execute_turns_an_early_sigterm_into_a_cancelled_outcome(host, monkeypatch):
    paths, calls = host

    def interrupted(run_dir):
        raise CancelledError("sigterm")

    monkeypatch.setattr(worker, "prepare_process", interrupted)
    assert worker.execute(paths.root) == 0
    outcome = _outcome(paths)
    assert outcome.cancelled and outcome.cancel_trigger == "sigterm" and outcome.exit_code is None


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #

def test_main_usage_errors(tmp_path, capsys):
    assert worker.main([]) == worker.EXIT_INVALID_JOB
    assert worker.main(["relative/run"]) == worker.EXIT_INVALID_JOB
    assert worker.main(["--exec"]) == worker.EXIT_INVALID_JOB
    assert worker.main([str(tmp_path / "missing")]) == worker.EXIT_INVALID_JOB
    assert "usage: python -m lrekit.service.worker" in capsys.readouterr().err


def test_worker_module_entry_point_and_job_host_command(tmp_path):
    result = subprocess.run([sys.executable, "-s", "-m", "lrekit.service.worker", "relative"],
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "PYTHONPATH": str(SRC)})
    assert result.returncode == worker.EXIT_INVALID_JOB and "absolute path" in result.stderr
    command = worker._job_host_command(tmp_path)
    from lrekit.service._proc import ISOLATION_FLAGS

    assert command[1:] == [*ISOLATION_FLAGS, "-m", "lrekit.service.worker", "--exec", str(tmp_path)]
    assert "-I" not in command


_ORPHAN_PROBE = textwrap.dedent(r"""
    import os, subprocess, sys, time
    from lrekit.service import worker
    grandchild = subprocess.Popen(["sleep", "60"])
    with open(sys.argv[1], "w") as handle:
        handle.write(f"{os.getpid()} {grandchild.pid}")
    worker._watch_supervisor()
    time.sleep(60)
""")


def test_a_job_host_dies_with_its_supervisor(tmp_path):
    """Review 2026-12-13: an orphaned job host would run unbounded, outside the watchdog."""

    ids = tmp_path / "ids"
    supervisor_src = textwrap.dedent(f"""
        import os, subprocess, sys, time
        env = dict(os.environ, LREKIT_SUPERVISOR_PID=str(os.getpid()))
        subprocess.Popen([sys.executable, "-s", "-c", {_ORPHAN_PROBE!r}, {str(ids)!r}], env=env)
        time.sleep(60)
    """)
    supervisor = subprocess.Popen([sys.executable, "-s", "-c", supervisor_src], start_new_session=True,
                                  env={**os.environ, "PYTHONPATH": str(SRC)}, stdin=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while not (ids.is_file() and ids.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.05)
        host, grandchild = map(int, ids.read_text().split())
        time.sleep(2 * worker.SUPERVISOR_WATCH_S)
        assert _proc.pid_alive(host) and _proc.pid_alive(grandchild)
        os.kill(supervisor.pid, signal.SIGKILL)
        # Leave the supervisor unreaped. A stalled submitter must not
        # prevent cleanup and a zombie still passes kill(pid, 0).
        deadline = time.monotonic() + 10
        while _proc.group_pids(supervisor.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _proc.group_pids(supervisor.pid)
        assert not _proc.pid_alive(host) and not _proc.pid_alive(grandchild)
    finally:
        try:
            os.killpg(supervisor.pid, signal.SIGKILL)
        except OSError:
            pass
        supervisor.wait(10)


def test_a_job_host_whose_supervisor_is_already_gone_does_not_start(tmp_path):
    result = subprocess.run(
        [sys.executable, "-s", "-c", "from lrekit.service import worker; worker._watch_supervisor(); "
                                     "print('ran')"],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": str(SRC), "LREKIT_SUPERVISOR_PID": "99999999"})
    assert result.returncode == -signal.SIGKILL and "ran" not in result.stdout


# --------------------------------------------------------------------------- #
# Slow: real processes, real collaborators                                      #
# --------------------------------------------------------------------------- #

#: What the end-to-end run below needs.  Not ``_proc``: with no tied submitter
#: and no breach, a probe that raises is logged once and supervision goes on.
_COLLABORATORS = {
    "events.EventSink": lambda: events_module.EventSink.__init__,
    "events.BannerBridge": lambda: events_module.BannerBridge.__init__,
    "events.read_events": lambda: events_module.read_events,
    "cancel.CancelToken": lambda: cancel_module.CancelToken.__init__,
    "provenance.collect_provenance": lambda: provenance_module.collect_provenance,
    "provenance.write_provenance": lambda: provenance_module.write_provenance,
    "manifest.classify": lambda: manifest_module.classify,
    "subassemblies.resolve_membership": lambda: subassemblies_module.resolve_membership,
}


def _stubbed_collaborators() -> list[str]:
    return [name for name, get in _COLLABORATORS.items()
            if "raise NotImplementedError" in inspect.getsource(get())]


@pytest.mark.slow
def test_prepare_process_isolates_the_job_host(tmp_path):
    """Separate interpreter: chdir, Agg, x64, per-software_id JAX cache (imports JAX)."""

    paths = RunPaths(tmp_path, new_run_id()).create()
    _io.atomic_write_json(paths.manifest, {"provenance": {"software_id": "sw:" + "c" * 64}})
    code = textwrap.dedent(f"""
        import json, os, sys
        from pathlib import Path
        from lrekit.service.worker import prepare_process
        prepare_process(Path({str(paths.root)!r}))
        import jax, matplotlib
        print(json.dumps({{"cwd": os.getcwd(), "backend": matplotlib.get_backend(),
                          "x64": bool(jax.config.jax_enable_x64),
                          "cache": jax.config.jax_compilation_cache_dir,
                          "runner_loaded": "lrekit.application.runner" in sys.modules}}))
    """)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    env.pop("MPLBACKEND", None)
    result = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True,
                            timeout=300, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["cwd"] == str(paths.root)
    assert report["backend"].lower() == "agg" and report["x64"] is True
    assert report["cache"] == str(tmp_path / worker.JAX_CACHE_DIRNAME / ("c" * 64))
    assert report["runner_loaded"] is False


@pytest.mark.slow
def test_worker_end_to_end_with_the_real_runner_argparse_failure(tmp_path):
    """Real supervisor + job host + runner: an S03 argparse error ends the run failed in S03.

    Imports the runner (JAX, Matplotlib) in the job host: run it through the
    memory watchdog.
    """

    missing = _stubbed_collaborators()
    if missing:
        pytest.skip("M1 collaborators still stubbed: " + ", ".join(missing))
    provenance = provenance_module.collect_provenance()
    paths = RunPaths(tmp_path, new_run_id()).create()
    job = JobDocument("engine", workflow="design_package",
                      legacy_argv=("--no-banner", "--target-thrust=0"))
    job_sha = _io.atomic_write_json(paths.job, job.to_dict())
    prov_sha, software_id = provenance_module.write_provenance(paths.root, provenance)
    write_manifest(paths.root, RunRecordV2(
        paths.run_id, "engine", "queued", workflow="design_package", created_at=TS,
        submitted_job=FileRef("job.json", job_sha),
        stages=tuple(StageRecord(s, "pending", source="legacy_split") for s in LEGACY_RUNNER_STAGES),
        provenance=ProvenanceRef("provenance.json", prov_sha, software_id),
        backend=BackendInfo("local", resources=ResourceRequest(mem_gb=4.0, walltime_s=600))))
    env = {**os.environ, "PYTHONPATH": str(SRC), "LREKIT_KILL_GRACE_S": "5",
           "MPLCONFIGDIR": str(paths.root / ".mpl")}
    env.pop("LREKIT_TIE_TO_PID", None)
    with open(paths.worker_stdio, "wb") as stdio, _io.locked(paths.lock):
        proc = subprocess.Popen([sys.executable, "-s", "-m", "lrekit.service.worker", str(paths.root)],
                                stdin=subprocess.DEVNULL, stdout=stdio, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        _io.atomic_write_json(paths.backend, BackendHandle(
            "local", str(proc.pid), paths.run_id, str(paths.root), _io.utc_now_iso(),
            {"pgid": proc.pid, "host": "test"}).to_dict())
    try:
        assert proc.wait(timeout=480) == worker.EXIT_FAILED, paths.worker_stdio.read_text()[-3000:]
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    record = read_manifest(paths.root)
    assert record.run_status == "failed" and record.exit_code == 2
    # the runner's own argparse error (at 391385c: "thrust must be finite and
    # positive; got 0.0"), quoted from the stderr tail
    assert record.error.startswith("lrekit: error: ") and "thrust" in record.error
    assert record.error in paths.log.read_text(encoding="utf-8")
    failed = [s for s in record.stages if s.status == "failed"]
    assert len(failed) == 1 and failed[0].id in ("S02.resolve", "S03.thermo")   # hint, else initial stage
    assert failed[0].error == record.error
    assert _stages(record)["S04.performance"].status == "blocked"
    assert record.backend.native_id == str(proc.pid) and record.started_at and record.ended_at
    assert record.provenance.path == "provenance.json" and not record.warnings
    events = list(events_module.read_events(paths.events))
    assert events[0].type == "stage_started" and events[-1].type == "run_finished"
