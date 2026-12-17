"""Job-service API and LocalBackend (IBR-50, plan §1.2, §1.4, §4 "Local").

Most tests inject a fake through ``LocalBackend(command=...)``. The fake imports
``lrekit`` the way the worker would (``python -s`` + the backend's
``PYTHONPATH``), records what it saw in ``probe.json``, and in its
``supervise`` mode follows the supervisor's start/finish protocol
(run lock, ``backend.json`` check, queued -> running, events, final
manifest), so the API's queue, status, cancel and lost-worker paths are
exercised end to end without the runner.

The lifecycle tests run the real supervisor, job host and adapter with a
synthetic runner. Fast tests need no JAX. Their workers are tied to the
submitter and cleaned up in teardown.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

import lrekit
from lrekit.service import _io, _proc, api
from lrekit.service.backends import local as local_backend
from lrekit.service.backends.base import BackendCaps, BackendHandle, BackendStatus, ResourceRequest
from lrekit.service.backends.local import LocalBackend, release_reservation
from lrekit.service.errors import BackendError, JobRejectedError, UnknownRunError
from lrekit.service.legacy import LEGACY_PATH_FLAGS, LEGACY_RESEARCH_FLAGS
from lrekit.service.record import JobDocument, read_manifest
from lrekit.service.stage_ids import LEGACY_RUNNER_STAGES
from lrekit.service.store import canonical_path, run_paths

SRC = canonical_path(Path(lrekit.__file__).parent).parent
REPO = SRC.parent
RUNNER = SRC / "lrekit" / "application" / "runner.py"
ARGV = ["--no-banner", "--thrust", "13000"]

FAKE_WORKER = r'''
"""Fake worker for tests/service/test_api_local.py; stands in for lrekit.service.worker."""
import dataclasses, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path

import lrekit
from lrekit.service import _io
from lrekit.service.events import Event
from lrekit.service.manifest import ArtifactRecord
from lrekit.service.record import read_manifest, write_manifest

run_dir = Path(sys.argv[-1])
mode = os.environ.get("FAKE_MODE", "supervise")
duration = float(os.environ.get("FAKE_DURATION", "30"))
STARTED = ("S02.resolve", "S04.performance")
ENV_KEYS = ("PYTHONPATH", "MPLBACKEND", "NO_COLOR", "PYTHONUNBUFFERED", "MPLCONFIGDIR",
            "LREKIT_REPO_ROOT", "LREKIT_KILL_GRACE_S", "LREKIT_TIE_TO_PID", "PYTHONHOME")


def probe(**extra):
    doc = {"lrekit_file": lrekit.__file__, "cwd": os.getcwd(), "argv": sys.argv,
           "pid": os.getpid(), "pgid": os.getpgid(0), "sid": os.getsid(0),
           "stdin": os.path.realpath("/dev/fd/0") if os.path.exists("/dev/fd/0") else None,
           "no_user_site": bool(sys.flags.no_user_site),
           "env": {key: os.environ.get(key) for key in ENV_KEYS}}
    doc.update(extra)
    _io.atomic_write_json(run_dir / "probe.json", doc)


def submitter_alive():
    tie = os.environ.get("LREKIT_TIE_TO_PID")
    if not tie:
        return True
    try:
        os.kill(int(tie), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def nap(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not submitter_alive():
            os._exit(5)
        time.sleep(0.05)


def emit(type_, stage=None, **payload):
    path = run_dir / "events.jsonl"
    seq = 1
    if path.exists():
        seq = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) + 1
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(Event(run_dir.name, seq, _io.utc_now_iso(), type_, stage, payload).to_json_line())


def start():
    with _io.locked(run_dir / ".lock"):
        record = read_manifest(run_dir)
        handle = json.loads((run_dir / "backend.json").read_text(encoding="utf-8"))
        if record.run_status != "queued" or handle["native_id"] != str(os.getpid()):
            probe(refused=True)
            sys.exit(2)
        backend = dataclasses.replace(record.backend, native_id=str(os.getpid()), state="running")
        write_manifest(run_dir, record.evolve(run_status="running", started_at=_io.utc_now_iso(),
                                              backend=backend))


def artifact(path, role, fmt, **fields):
    data = (run_dir / "out" / path).read_bytes()
    return ArtifactRecord("sha256:" + hashlib.sha256(data).hexdigest(), path, len(data), role, fmt,
                          **fields)


def finish(run_status, inflight=None):
    out = run_dir / "out"
    artifacts = ()
    if run_status == "succeeded":
        (out / "contour.csv").write_text("x,r\n0,1\n", encoding="utf-8")
        (out / "wall.step").write_text("ISO-10303-21;\n", encoding="utf-8")
        artifacts = (
            artifact("contour.csv", "table", "csv", component="nozzle", stage="S05.contour"),
            artifact("wall.step", "cad.part", "step", component="regen", part_key="wall",
                     subassemblies=("thrust_chamber", "full_engine"), stage="S11.wall_cad"),
        )
    with _io.locked(run_dir / ".lock"):
        record = read_manifest(run_dir)
        stages, after = [], False
        for stage in record.stages:
            if stage.id == inflight:
                stages.append(dataclasses.replace(stage, status="cancelled"))
                after = True
            elif after:
                stages.append(dataclasses.replace(stage, status="blocked"))
            else:
                stages.append(dataclasses.replace(
                    stage, status="succeeded" if stage.id in STARTED else "skipped"))
        final = record.evolve(run_status=run_status, ended_at=_io.utc_now_iso(),
                              stages=tuple(stages), artifacts=artifacts,
                              package_status="complete" if run_status == "succeeded" else "partial",
                              exit_code=0 if run_status == "succeeded" else None)
        write_manifest(run_dir, final)
        if run_status == "cancelled":
            emit("cancelled", reason="user")
        emit("run_finished", run_status=run_status, verdict=None,
             package_status=final.package_status)


if mode == "probe":
    probe()
elif mode == "supervise":
    probe()
    start()
    emit("stage_started", "S02.resolve")
    emit("stage_finished", "S02.resolve", status="succeeded", provisional=True)
    emit("stage_started", "S04.performance")
    end = None if os.environ.get("FAKE_WAIT_FOR_FINISH") else time.monotonic() + duration
    while end is None or time.monotonic() < end:
        if (run_dir / "finish").exists():
            break
        if (run_dir / "CANCEL").exists():
            emit("cancel_requested", "S04.performance", hard=False, trigger="cancel_file")
            finish("cancelled", inflight="S04.performance")
            sys.exit(3)
        nap(0.05)
    finish("succeeded")
elif mode == "die_in_stage":
    probe()
    start()
    for stage in ("S02.resolve", "S04.performance"):
        emit("stage_started", stage)
        emit("stage_finished", stage, status="succeeded", provisional=True)
    emit("stage_started", "S05.contour")
    os._exit(1)
elif mode == "outcome_then_die":
    from lrekit.service.legacy import LegacyOutcome
    probe()
    start()
    for stage in ("S02.resolve", "S04.performance"):
        emit("stage_started", stage)
        emit("stage_finished", stage, status="succeeded", provisional=True)
    emit("stage_started", "S05.contour")
    (run_dir / "out" / "contour.csv").write_text("x,r\n0,1\n", encoding="utf-8")
    outcome = LegacyOutcome(2, 1.5, False, stages_seen=("S02.resolve", "S04.performance", "S05.contour"),
                            last_stage="S05.contour", failed_stage="S05.contour",
                            error="contour failed the export gate: eps 4.524")
    _io.atomic_write_json(run_dir / "outcome.json", outcome.to_dict())
    os._exit(1)                                  # the supervisor dies before finalising
elif mode in ("sleep", "stubborn"):
    if mode == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    probe()
    nap(120)
elif mode == "orphan":
    from lrekit.service import _proc
    start()
    child = subprocess.Popen([sys.executable, "-c",
                              "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                              "time.sleep(60)"])
    if os.environ.get("FAKE_RECORD_JOB_HOST", "1") == "1":
        # what worker.supervise does right after it spawns the job host
        with _io.locked(run_dir / ".lock"):
            record = read_manifest(run_dir)
            extra = {**record.backend.extra,
                     "job_host": {"pid": child.pid, "start": _proc.process_start(child.pid)}}
            write_manifest(run_dir, record.evolve(backend=dataclasses.replace(record.backend, extra=extra)))
    probe(child=child.pid)
'''


# --------------------------------------------------------------------------- #
# fixtures                                                                      #
# --------------------------------------------------------------------------- #

@pytest.fixture
def store(tmp_path):
    root = tmp_path / "store"
    yield root
    # Teardown: nothing launched by a test may outlive it.
    for run_dir in sorted((root / "runs").glob("*")):
        handle = local_backend.read_handle(run_dir)
        if handle is None or handle.native_id.startswith(local_backend.QUEUED_PREFIX):
            continue
        try:
            os.killpg(int(handle.extra["pgid"]), signal.SIGKILL)
        except OSError:
            pass
    with local_backend._CHILDREN_LOCK:
        for proc in local_backend._CHILDREN.values():
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(10)
            except Exception:  # noqa: BLE001 - teardown best effort
                pass


def _proc_stubbed() -> bool:
    """LocalBackend's liveness checks need ``_proc.pid_alive``/``group_pids`` (another module)."""

    return any("raise NotImplementedError" in inspect.getsource(fn)
               for fn in (_proc.pid_alive, _proc.group_pids))


@pytest.fixture
def fake(tmp_path):
    """``fake(mode, **backend_kwargs)`` registers a LocalBackend running the fake worker."""

    if _proc_stubbed():
        pytest.skip("lrekit.service._proc.pid_alive/group_pids are still M1 stubs")
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    previous = api.register_backend(None, name="local")

    def make(mode: str = "supervise", *, duration: float = 30.0, extra_env=None,
             **kwargs) -> LocalBackend:
        options = dict(max_cpus=4, max_mem_gb=8.0, kill_grace_s=0.3, supervisor_finalise_s=0.3,
                       tie_to_submitter=True)
        options.update(kwargs)
        env = {"FAKE_MODE": mode, "FAKE_DURATION": str(duration), **dict(extra_env or {})}
        backend = LocalBackend(command=[sys.executable, "-s", str(script)], env=env, **options)
        api.register_backend(backend)
        return backend

    yield make
    api.register_backend(previous, name="local")


class RecordingBackend:
    """A backend that launches nothing and records what the run directory held at submit."""

    name = "local"
    tie_to_submitter = False

    def __init__(self) -> None:
        self.seen: list[dict] = []

    def capabilities(self) -> BackendCaps:
        return BackendCaps("local", 4, 8.0)

    def submit(self, bundle, res):
        run_dir = Path(bundle.run_dir)
        self.seen.append({
            "job": json.loads((run_dir / "job.json").read_text(encoding="utf-8")),
            "manifest": json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")),
            "provenance": (run_dir / "provenance.json").is_file(),
            "backend_json": (run_dir / "backend.json").exists(),
            "bundle": bundle, "res": res,
        })
        return BackendHandle("local", "queued:" + bundle.run_id, bundle.run_id, bundle.run_dir,
                             _io.utc_now_iso(), {"state": "queued"})

    def status(self, h):
        return BackendStatus("queued", h.native_id, _io.utc_now_iso())

    def cancel(self, h, hard=False):
        pass


@pytest.fixture
def recording():
    backend = RecordingBackend()
    previous = api.register_backend(backend)
    yield backend
    api.register_backend(previous, name="local")


def _job(argv=ARGV, **changes) -> dict:
    doc = {"job_kind": "engine", "workflow": "design_package", "legacy_argv": list(argv)}
    doc.update(changes)
    return doc


def _wait_for(predicate, timeout_s: float = 20.0, what: str = "condition"):
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _probe(handle) -> dict:
    path = Path(handle.run_dir) / "probe.json"
    _wait_for(path.is_file, what=f"{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _events(run_dir) -> list[dict]:
    path = Path(run_dir) / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# --------------------------------------------------------------------------- #
# launch recipe                                                                 #
# --------------------------------------------------------------------------- #

def test_worker_command_and_env_import_the_callers_lrekit(tmp_path, monkeypatch):
    from lrekit.service.worker import WORKER_ENV

    monkeypatch.setenv("PYTHONHOME", "/somewhere/else")
    monkeypatch.setenv("LREKIT_TIE_TO_PID", "1")
    monkeypatch.setenv("LREKIT_SUPERVISOR_PID", "1")
    monkeypatch.setenv("LREKIT_EXPECTED_LREKIT_PATH", "/elsewhere/src/lrekit")
    backend = LocalBackend(kill_grace_s=7.5)
    run_dir = tmp_path / "runs" / "20261212T153012Z-0123456789ab"
    run_dir.mkdir(parents=True)
    command = backend.worker_command(run_dir)
    from lrekit.service._proc import ISOLATION_FLAGS

    assert command == [sys.executable, *ISOLATION_FLAGS, "-m", "lrekit.service.worker", str(run_dir)]
    assert "-I" not in command                       # -I drops PYTHONPATH (module docstring)
    env = backend.worker_env(run_dir)
    assert env["PYTHONPATH"] == str(SRC)
    assert env["MPLBACKEND"] == "Agg" and env["NO_COLOR"] == "1" and env["PYTHONUNBUFFERED"] == "1"
    assert env["MPLCONFIGDIR"] == str(run_dir / ".mpl")
    assert env["LREKIT_REPO_ROOT"] == str(REPO)
    assert env["LREKIT_KILL_GRACE_S"] == "7.5"
    assert "PYTHONHOME" not in env
    assert "LREKIT_TIE_TO_PID" not in env            # only from the run's own manifest
    assert "LREKIT_SUPERVISOR_PID" not in env        # set per job host by the supervisor
    assert "LREKIT_EXPECTED_LREKIT_PATH" not in env
    assert set(WORKER_ENV) - {"LREKIT_TIE_TO_PID"} <= set(env)
    # an explicit src_root wins over everything
    assert LocalBackend(src_root=tmp_path).worker_env(run_dir)["PYTHONPATH"] == str(canonical_path(tmp_path))
    assert LocalBackend(command=["fake", "-x"]).worker_command(run_dir) == ["fake", "-x", str(run_dir)]


def test_capabilities_and_constructor_checks():
    backend = LocalBackend(max_cpus=3, max_mem_gb=5.0)
    caps = backend.capabilities()
    assert (caps.name, caps.cpus, caps.mem_gb, caps.arrays, caps.mpi, caps.shared_fs) == (
        "local", 3, 5.0, True, False, True)
    assert set(caps.arch) <= {"arm64", "x86_64"}
    default = LocalBackend()
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    assert default.max_mem_gb == pytest.approx(0.75 * physical)
    assert default.max_concurrent == 1
    for bad in (dict(max_concurrent=0), dict(max_mem_gb=0.0), dict(command="python worker"),
                dict(kill_grace_s=-1.0)):
        with pytest.raises(ValueError):
            LocalBackend(**bad)


def test_no_runner_flag_is_a_prefix_of_a_path_or_research_flag():
    """validate refuses abbreviations of path flags and stamps abbreviations of research
    flags; neither may hit an exact runner flag (argparse ``allow_abbrev``)."""

    text = RUNNER.read_text(encoding="utf-8")
    flags = set()
    for call in re.findall(r'add_argument\(\s*((?:"-[^"]+"\s*,\s*)*"-[^"]+")', text):
        flags.update(re.findall(r'"(-[^"]+)"', call))
    assert len(flags) > 300
    for target in (*LEGACY_PATH_FLAGS, *LEGACY_RESEARCH_FLAGS):
        assert target in flags
        assert [f for f in flags if f != target and target.startswith(f)] == []


# --------------------------------------------------------------------------- #
# validate                                                                      #
# --------------------------------------------------------------------------- #

def test_validate_accepts_a_design_package_without_side_effects(tmp_path, recording):
    report = api.validate(_job())
    assert report.ok and report.errors == () and report.applicability == "supported"
    assert isinstance(report.job, JobDocument) and report.job.legacy_argv == tuple(ARGV)
    assert isinstance(report.resources, ResourceRequest)
    assert recording.seen == []


def test_validate_collects_every_refusal(tmp_path, recording):
    argv = ["-i", "--interact", "--engine-mdo", "--", "--frozen-gas", "x",
            "--frozen-gas-table", "missing.json", "--release-evidence-manifest=/no/such.json",
            "--mdo-chamber-property-table", "catalog", "--allow-unconv"]
    report = api.validate(_job(argv))
    assert not report.ok
    text = "\n".join(report.errors)
    assert "refused token(s) -i, --interact, --engine-mdo, --:" in text
    assert "--frozen-gas: abbreviation of --frozen-gas-table" in text
    assert "missing.json: a relative path needs submit_cwd" in text
    assert "/no/such.json: no such file" in text
    assert "catalog" not in text                     # a literal of its flag
    assert report.applicability == "research"
    assert "--allow-unconverged" in report.warnings[0]

    staged_dir = tmp_path / "cwd"
    staged_dir.mkdir()
    (staged_dir / "cp.json").write_text("{}", encoding="utf-8")
    ok = api.validate(_job(["--no-banner", "--frozen-gas-table", "cp.json"], submit_cwd=str(staged_dir)))
    assert ok.ok, ok.errors
    assert api.validate(_job(["--frozen-gas-table"], submit_cwd=str(staged_dir))).errors == (
        "--frozen-gas-table needs a value",)


def test_validate_refuses_what_m1_cannot_run(recording):
    assert "interactive menu" in api.validate(_job([])).errors[0]
    spec = api.validate({"job_kind": "engine", "workflow": "analyze", "spec": {"mission": {}}})
    assert not spec.ok and "not implemented in M1" in spec.errors[0]
    assert "invalid job document" in api.validate({**_job(), "typo": 1}).errors[0]
    with pytest.raises(ValueError):
        api.validate(_job(), backend="no-such-backend")
    slurm = api.validate(_job(), backend="slurm")
    assert not slurm.ok and "not available in M1" in slurm.errors[0]


def test_validate_checks_the_estimate_against_the_backend():
    report = api.validate(_job(), backend=LocalBackend(max_mem_gb=0.5))
    assert not report.ok
    assert any(e.startswith("resources: needs") for e in report.errors)


# --------------------------------------------------------------------------- #
# submit                                                                        #
# --------------------------------------------------------------------------- #

def test_submit_writes_job_and_queued_manifest_before_the_backend(store, recording):
    handle = api.submit(_job(label="unit"), store=store, tie_to_submitter=True)
    assert handle.native_id is None and handle.backend == "local"
    run_dir = Path(handle.run_dir)
    assert run_dir == store.resolve() / "runs" / handle.run_id
    [seen] = recording.seen
    assert seen["provenance"] and not seen["backend_json"]
    manifest = seen["manifest"]
    assert manifest["run_status"] == "queued" and manifest["package_status"] == "in_progress"
    assert [s["id"] for s in manifest["stages"]] == list(LEGACY_RUNNER_STAGES)
    assert {s["status"] for s in manifest["stages"]} == {"pending"}
    assert {s["source"] for s in manifest["stages"]} == {"legacy_split"}
    assert manifest["backend"]["extra"] == {"tie_to_pid": os.getpid()}
    assert manifest["backend"]["resources"] == seen["res"].to_dict()
    assert manifest["label"] == "unit" and manifest["applicability"] == "supported"
    assert seen["job"]["legacy_argv"] == ARGV
    record = read_manifest(run_dir)
    assert record.submitted_job.sha256 == _io.sha256_file(run_dir / "job.json")[0]
    assert record.provenance.sha256 == _io.sha256_file(run_dir / "provenance.json")[0]
    assert seen["bundle"].run_dir == str(run_dir) and seen["bundle"].git_sha == json.loads(
        (run_dir / "provenance.json").read_text(encoding="utf-8"))["git_sha"]
    assert api.status(handle.run_id, store=store).run_status == "queued"


def test_rejected_job_leaves_no_trace(store, recording):
    with pytest.raises(JobRejectedError) as info:
        api.submit(_job(["-i"]), store=store)
    assert not info.value.report.ok
    with pytest.raises(JobRejectedError):
        api.submit(_job(), store=store, resources=ResourceRequest(mem_gb=64.0))
    assert not (store / "runs").exists() or list((store / "runs").iterdir()) == []
    assert recording.seen == []


def test_submit_legacy_argv_expands_argfiles_and_stages_inputs(tmp_path, store, recording):
    cwd = tmp_path / "work"
    (cwd / "tables").mkdir(parents=True)
    (cwd / "tables" / "cp.json").write_text('{"cp": 1}', encoding="utf-8")
    (cwd / "case.args").write_text("# demo\n--no-banner\n--frozen-gas-table tables/cp.json\n",
                                   encoding="utf-8")
    handle = api.submit_legacy_argv(["@case.args", "--thrust", "13000"], cwd=cwd, store=store,
                                    label="argfile")
    job = read_job(Path(handle.run_dir))
    assert job.submit_cwd == str(canonical_path(cwd))
    assert [a.resolved for a in job.argfiles] == [str(canonical_path(cwd / "case.args"))]
    [ref] = job.inputs
    assert ref.flag == "--frozen-gas-table" and ref.given == "tables/cp.json"
    assert ref.source == str(canonical_path(cwd / "tables" / "cp.json"))
    assert re.fullmatch(r"inputs/[0-9a-f]{12}-cp\.json", ref.path)
    assert job.legacy_argv == ("--no-banner", "--frozen-gas-table", ref.path, "--thrust", "13000")
    assert (Path(handle.run_dir) / ref.path).read_text(encoding="utf-8") == '{"cp": 1}'
    # a staged job.json re-validates against its sources
    again = api.validate(job)
    assert again.ok and again.job.inputs == () and ref.source in again.job.legacy_argv
    with pytest.raises(ValueError):
        api.submit_legacy_argv(["@missing.args"], cwd=cwd, store=store)


def read_job(run_dir: Path) -> JobDocument:
    return JobDocument.from_dict(json.loads((run_dir / "job.json").read_text(encoding="utf-8")))


def test_launch_runs_the_callers_lrekit_in_its_own_session(store, fake):
    fake("probe")
    handle = api.submit(_job(), store=store)
    probe = _probe(handle)
    run_dir = Path(handle.run_dir)
    assert canonical_path(probe["lrekit_file"]) == canonical_path(lrekit.__file__)
    assert canonical_path(probe["cwd"]) == run_dir
    assert probe["pid"] == probe["pgid"] == probe["sid"] == int(handle.native_id)
    assert probe["no_user_site"] is True
    env = probe["env"]
    assert env["PYTHONPATH"] == str(SRC) and env["MPLBACKEND"] == "Agg"
    assert env["LREKIT_REPO_ROOT"] == str(REPO) and env["MPLCONFIGDIR"] == str(run_dir / ".mpl")
    assert env["LREKIT_TIE_TO_PID"] == str(os.getpid()) and env["PYTHONHOME"] is None
    backend_doc = json.loads((run_dir / "backend.json").read_text(encoding="utf-8"))
    assert backend_doc["native_id"] == handle.native_id
    assert backend_doc["extra"]["pgid"] == int(handle.native_id)
    reservations = json.loads((store / "local" / "running.json").read_text(encoding="utf-8"))
    assert handle.run_id in reservations["reservations"]


def test_backend_launch_failure_ends_the_run_failed(store, fake, tmp_path):
    api.register_backend(LocalBackend(command=[str(tmp_path / "no-such-python")], max_mem_gb=8.0))
    with pytest.raises(BackendError, match="could not launch"):
        api.submit(_job(), store=store)
    [run_dir] = list((store / "runs").iterdir())
    record = read_manifest(run_dir)
    assert record.run_status == "failed" and "could not launch" in record.error
    assert {s.status for s in record.stages} == {"blocked"} and record.package_status == "partial"
    assert [e["type"] for e in _events(run_dir)] == ["failed", "run_finished"]
    assert not (run_dir / "backend.json").exists()


# --------------------------------------------------------------------------- #
# status and the lost-worker path                                               #
# --------------------------------------------------------------------------- #

def test_running_status_and_soft_cancel_at_a_boundary(store, fake):
    fake("supervise")
    handle = api.submit(_job(), store=store)
    _wait_for(lambda: api.status(handle.run_id, store=store).current_stage == "S04.performance",
              what="S04 boundary")
    current = api.status(handle.run_id, store=store)
    assert current.run_status == "running" and current.backend_state == "running"
    assert current.last_seq == 3
    boundary = time.time()
    api.cancel(handle.run_id, store=store)
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert final.run_status == "cancelled"
    assert dict((s.id, s.status) for s in final.stages)["S04.performance"] == "cancelled"
    record = read_manifest(Path(handle.run_dir))
    ended = datetime.fromisoformat(record.ended_at.replace("Z", "+00:00")).timestamp()
    assert ended - boundary < 5.0
    assert json.loads((Path(handle.run_dir) / "CANCEL").read_text())["requested_by"] == "api"


def test_lost_worker_without_stages_is_ended_failed_and_blocked(store, fake):
    fake("probe")
    handle = api.submit(_job(), store=store)
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert final.run_status == "failed" and final.backend_state == "lost"
    assert final.error.startswith("worker lost: supervisor pid ")
    assert api.status(handle.run_id, store=store).backend_state is None   # terminal: not asked
    assert {s.status for s in final.stages} == {"blocked"}
    record = read_manifest(Path(handle.run_dir))
    assert record.backend.state == "lost" and record.ended_at is not None
    types = [e["type"] for e in _events(handle.run_dir)]
    assert types[-2:] == ["failed", "run_finished"]
    assert all(t == "stage_finished" for t in types[:-2])   # corrective, one per stage
    # the next admission pass prunes the dead worker's reservation
    api.dispatch_pending(store=store)
    reservations = json.loads((store / "local" / "running.json").read_text(encoding="utf-8"))
    assert reservations["reservations"] == {}


def test_lost_worker_fails_its_in_flight_stage(store, fake):
    fake("die_in_stage")
    handle = api.submit(_job(), store=store)
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    stages = {s.id: s.status for s in final.stages}
    assert final.run_status == "failed" and final.current_stage == "S05.contour"
    assert stages["S05.contour"] == "failed"
    assert stages["S02.resolve"] == stages["S04.performance"] == "succeeded"
    assert stages["S03.thermo"] == "succeeded"              # always-run, implied by S04
    assert stages["S12.contour_figures"] == stages["S14.summary"] == "blocked"
    record = read_manifest(Path(handle.run_dir))
    contour = next(s for s in record.stages if s.id == "S05.contour")
    assert contour.error == record.error and contour.error.startswith("worker lost:")
    corrective = [e for e in _events(handle.run_dir)
                  if e["type"] == "stage_finished" and e["payload"].get("corrective")]
    assert {e["stage"] for e in corrective} >= {"S05.contour", "S03.thermo", "S14.summary"}


def test_lost_supervisor_after_the_job_host_finished_honours_its_outcome(store, fake):
    fake("outcome_then_die")
    handle = api.submit(_job(), store=store)
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    record = read_manifest(Path(handle.run_dir))
    assert final.run_status == "failed" and record.exit_code == 2
    assert record.error == "contour failed the export gate: eps 4.524"
    assert {s.id: s.status for s in record.stages}["S05.contour"] == "failed"
    assert any(w.startswith("worker lost after the job host finished") for w in record.warnings)
    assert any(w.startswith("artifact hashes were taken by api.status at ") for w in record.warnings)
    [contour] = [a for a in record.artifacts if a.path == "contour.csv"]
    assert contour.stage == "S05.contour" and contour.status == "partial"
    assert len(record.subassemblies) > 0                   # resolved as the supervisor would


def test_orphaned_job_host_is_killed_before_the_run_counts_as_lost(store, fake):
    fake("orphan")
    handle = api.submit(_job(), store=store)
    child = _probe(handle)["child"]
    supervisor = int(handle.native_id)
    _wait_for(lambda: local_backend._child_state(handle.run_dir, supervisor) == (False, 0),
              what="supervisor exit")
    first = api.status(handle.run_id, store=store)         # the orphan is SIGKILLed, not ended over
    assert first.run_status == "running" and first.backend_state == "running"
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert final.run_status == "failed"
    _wait_for(lambda: not _alive(child), what="orphan to die")


def test_hard_cancel_terminates_the_group_and_ends_the_run_cancelled(store, fake):
    fake("sleep")
    handle = api.submit(_job(), store=store)
    _probe(handle)
    api.cancel(handle.run_id, hard=True, store=store)
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert final.run_status == "cancelled" and final.error is None
    request = json.loads((Path(handle.run_dir) / "CANCEL").read_text())
    assert request["hard"] is True and request["reason"] == "user"
    types = [e["type"] for e in _events(handle.run_dir)]
    assert types[-2:] == ["cancelled", "run_finished"]


def test_hard_cancel_escalates_to_sigkill_after_the_deadline(store, fake):
    fake("stubborn")
    handle = api.submit(_job(), store=store)
    _probe(handle)
    started = time.monotonic()
    api.cancel(handle.run_id, hard=True, store=store)
    assert _alive(int(handle.native_id))                    # SIGTERM is ignored
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert final.run_status == "cancelled"
    assert time.monotonic() - started < 10.0


# --------------------------------------------------------------------------- #
# process identity (review 2026-12-13): pid reuse, stale children, ended runs   #
# --------------------------------------------------------------------------- #

def _unrelated_group_leader() -> subprocess.Popen:
    """A session leader that is not ours: what a reused pid looks like on macOS."""

    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            start_new_session=True, stdin=subprocess.DEVNULL)


def _point_handle_at(store: Path, run_dir: Path, pid: int) -> None:
    """Rewrite backend.json and the reservation as if *pid* reused the supervisor's pid.

    The start token stays the original supervisor's, as it would after reuse.
    """

    doc = json.loads((run_dir / "backend.json").read_text(encoding="utf-8"))
    assert doc["extra"]["start"]                       # recorded at launch
    doc["native_id"], doc["extra"]["pgid"] = str(pid), pid
    _io.atomic_write_json(run_dir / "backend.json", doc)
    reservations = json.loads((store / "local" / "running.json").read_text(encoding="utf-8"))
    entry = reservations["reservations"][run_dir.name]
    entry["pid"] = entry["pgid"] = pid
    _io.atomic_write_json(store / "local" / "running.json", reservations)


def test_a_reused_supervisor_pid_is_lost_and_never_signalled(store, fake):
    fake("supervise", duration=60.0)
    handle = api.submit(_job(), store=store)
    run_dir = Path(handle.run_dir)
    _wait_for(lambda: read_manifest(run_dir).run_status == "running", what="running")
    os.killpg(int(handle.native_id), signal.SIGKILL)
    _wait_for(lambda: local_backend._child_state(run_dir, int(handle.native_id)) is not None
              and not local_backend._child_state(run_dir, int(handle.native_id))[0], what="exit")
    unrelated = _unrelated_group_leader()
    try:
        _point_handle_at(store, run_dir, unrelated.pid)
        api.cancel(handle.run_id, hard=True, store=store)   # must not SIGTERM the stranger
        final = api.status(handle.run_id, store=store)
        assert final.run_status == "cancelled" and final.backend_state == "lost"
        # the next submission is admitted: the dead run's reservation was pruned
        second = api.submit(_job(), store=store)
        assert second.native_id is not None
        api.cancel(second.run_id, hard=True, store=store)
        api.wait(second.run_id, timeout_s=20, poll_s=0.05, store=store)
        time.sleep(0.8)                                    # past kill_grace + finalise (deadline)
        assert unrelated.poll() is None, "an unrelated process was signalled"
    finally:
        unrelated.kill()
        unrelated.wait(10)


def test_a_handle_from_before_the_boot_is_lost(store, fake, monkeypatch):
    fake("supervise", duration=60.0)
    handle = api.submit(_job(), store=store)
    run_dir = Path(handle.run_dir)
    _wait_for(lambda: read_manifest(run_dir).run_status == "running", what="running")
    os.killpg(int(handle.native_id), signal.SIGKILL)
    unrelated = _unrelated_group_leader()
    try:
        doc = json.loads((run_dir / "backend.json").read_text(encoding="utf-8"))
        del doc["extra"]["start"]                         # a handle written before tokens existed
        doc["native_id"], doc["extra"]["pgid"] = str(unrelated.pid), unrelated.pid
        doc["submitted_at"] = "2000-01-01T00:00:00Z"
        _io.atomic_write_json(run_dir / "backend.json", doc)
        assert api.status(handle.run_id, store=store).run_status == "failed"
        assert unrelated.poll() is None
    finally:
        unrelated.kill()
        unrelated.wait(10)


def test_an_orphan_that_was_never_recorded_is_not_signalled(store, fake):
    fake("orphan", extra_env={"FAKE_RECORD_JOB_HOST": "0"})
    handle = api.submit(_job(), store=store)
    child = _probe(handle)["child"]
    try:
        supervisor = int(handle.native_id)
        _wait_for(lambda: local_backend._child_state(handle.run_dir, supervisor) == (False, 0),
                  what="supervisor exit")
        # Not provably this run's (group numbers are reused once a group ends): lost, no signal.
        final = api.status(handle.run_id, store=store)
        assert final.run_status == "failed" and final.backend_state == "lost"
        assert _alive(child)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except OSError:
            pass


def test_a_stale_child_entry_never_overrides_another_runs_identity(store, fake):
    fake("supervise", duration=60.0)
    handle = api.submit(_job(), store=store)
    run_dir = Path(handle.run_dir)
    _wait_for(lambda: read_manifest(run_dir).run_status == "running", what="running")
    supervisor = int(handle.native_id)
    # As if another process had launched this supervisor, and an exited child
    # of this process (another run) had once had the same pid.
    with local_backend._CHILDREN_LOCK:
        mine = local_backend._CHILDREN.pop(str(run_dir))
        local_backend._EXITED[str(run_dir.parent / "20000101T000000Z-000000000000")] = (supervisor, 0)
    try:
        first = api.status(handle.run_id, store=store)
        assert first.run_status == "running" and first.backend_state == "running"
        assert mine.poll() is None, "a healthy supervisor was killed"
    finally:
        with local_backend._CHILDREN_LOCK:
            local_backend._CHILDREN[str(run_dir)] = mine
    api.cancel(handle.run_id, store=store)
    assert api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store).run_status == "cancelled"


def test_reaped_supervisors_are_forgotten(store, fake):
    fake("supervise", duration=0.1)
    handle = api.submit(_job(), store=store)
    assert api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store).run_status == "succeeded"
    with local_backend._CHILDREN_LOCK:
        proc = local_backend._CHILDREN.get(handle.run_dir)
    if proc is not None:
        proc.wait(10)                                       # the manifest ends before the process
    local_backend._reap_children()
    with local_backend._CHILDREN_LOCK:
        assert handle.run_dir not in local_backend._CHILDREN
        assert local_backend._EXITED[handle.run_dir] == (int(handle.native_id), 0)


def _zombie_children() -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,stat="], capture_output=True, text=True,
                         timeout=10, check=True).stdout
    me = os.getpid()
    return [int(pid) for pid, ppid, stat in (line.split()[:3] for line in out.splitlines() if line.strip())
            if int(ppid) == me and stat.startswith("Z")]


def test_the_deadline_helper_leaves_no_zombie_and_kills_only_the_named_process():
    backend = LocalBackend(kill_grace_s=0.2, supervisor_finalise_s=0.1)
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    target = subprocess.Popen(sleeper, start_new_session=True, stdin=subprocess.DEVNULL)
    reused = subprocess.Popen(sleeper, start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        started = time.monotonic()
        backend._schedule_deadline_kill(target.pid, target.pid, _proc.process_start(target.pid))
        # a token from another process: what the handle holds after the pid was reused
        backend._schedule_deadline_kill(reused.pid, reused.pid, _proc.process_start(os.getpid()))
        assert time.monotonic() - started < 10              # the helper's parent exits at once
        assert _zombie_children() == []
        assert target.wait(10) == -signal.SIGKILL
        time.sleep(1.0)
        assert reused.poll() is None
    finally:
        for proc in (target, reused):
            if proc.poll() is None:
                proc.kill()
            proc.wait(10)


def test_cancel_never_writes_into_an_ended_run(store, fake):
    backend = fake("supervise", duration=0.1)
    handle = api.submit(_job(), store=store)
    assert api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store).run_status == "succeeded"
    cancel_file = Path(handle.run_dir) / "CANCEL"
    api.cancel(handle.run_id, hard=True, store=store)
    assert not cancel_file.exists()
    backend.cancel(local_backend.read_handle(Path(handle.run_dir)), hard=True)
    assert not cancel_file.exists()


# --------------------------------------------------------------------------- #
# admission and the queue                                                       #
# --------------------------------------------------------------------------- #

def test_admission_is_fifo_and_bounded_by_max_concurrent(store, fake):
    fake("supervise", extra_env={"FAKE_WAIT_FOR_FINISH": "1"})
    first = api.submit(_job(), store=store)
    second = api.submit(_job(), store=store)
    third = api.submit(_job(), store=store)
    assert first.native_id is not None
    assert second.native_id is None and third.native_id is None
    assert api.status(second.run_id, store=store).backend_state == "queued"
    assert not (Path(second.run_dir) / "backend.json").exists()
    for handle in (first, second, third):
        (Path(handle.run_dir) / "finish").touch()
        assert api.wait(handle.run_id, timeout_s=30, poll_s=0.05, store=store).run_status == "succeeded"
    records = [read_manifest(Path(h.run_dir)) for h in (first, second, third)]
    assert records[1].started_at >= records[0].ended_at
    assert records[2].started_at >= records[1].ended_at


def test_admission_respects_the_memory_budget(store, fake):
    fake("supervise", duration=30.0, max_concurrent=4, max_mem_gb=5.0)
    small = ResourceRequest(mem_gb=2.0)
    first = api.submit(_job(), store=store, resources=small)
    second = api.submit(_job(), store=store, resources=small)
    third = api.submit(_job(), store=store, resources=small)   # 6 GB > 5 GB budget
    assert first.native_id and second.native_id and third.native_id is None
    api.cancel(first.run_id, store=store)
    api.wait(first.run_id, timeout_s=20, poll_s=0.05, store=store)
    _wait_for(lambda: api.dispatch_pending(store=store) or (Path(third.run_dir) / "backend.json").exists(),
              what="third run to launch")
    for handle in (second, third):
        api.cancel(handle.run_id, store=store)
        assert api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store).run_status == "cancelled"


def test_cancelling_a_queued_run_ends_it_without_a_launch(store, fake):
    fake("supervise", duration=30.0)
    running = api.submit(_job(), store=store)
    queued = api.submit(_job(), store=store)
    api.cancel(queued.run_id, store=store)
    record = read_manifest(Path(queued.run_dir))
    assert record.run_status == "cancelled" and record.package_status == "partial"
    assert {s.status for s in record.stages} == {"blocked"} and record.error is None
    assert [e["type"] for e in _events(queued.run_dir)] == ["cancelled", "run_finished"]
    api.cancel(running.run_id, store=store)
    api.wait(running.run_id, timeout_s=20, poll_s=0.05, store=store)
    api.dispatch_pending(store=store)
    assert not (Path(queued.run_dir) / "backend.json").exists()
    # cancelling an ended run is a no-op
    before = (Path(queued.run_dir) / "manifest.json").read_bytes()
    api.cancel(queued.run_id, hard=True, store=store)
    assert (Path(queued.run_dir) / "manifest.json").read_bytes() == before


def test_dispatcher_ends_a_queued_run_that_carries_a_cancel_file(store, fake):
    from lrekit.service.cancel import CancelToken

    fake("supervise", duration=30.0)
    running = api.submit(_job(), store=store)
    queued = api.submit(_job(), store=store)
    CancelToken(Path(queued.run_dir)).request(requested_by="api")   # e.g. an API that died mid-cancel
    api.cancel(running.run_id, store=store)
    api.wait(running.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert api.dispatch_pending(store=store) == []
    assert read_manifest(Path(queued.run_dir)).run_status == "cancelled"


def test_reservations_are_released_and_rebuilt(store, fake):
    fake("supervise", duration=30.0)
    handle = api.submit(_job(), store=store)
    path = store / "local" / "running.json"
    path.write_text("not json", encoding="utf-8")       # a torn or foreign file is rebuilt
    queued = api.submit(_job(), store=store)
    assert queued.native_id is None                     # the rebuilt state still counts the run
    assert handle.run_id in json.loads(path.read_text(encoding="utf-8"))["reservations"]
    release_reservation(store, handle.run_id)
    assert handle.run_id not in json.loads(path.read_text(encoding="utf-8"))["reservations"]
    release_reservation(store, handle.run_id)            # idempotent
    for run in (queued, handle):
        api.cancel(run.run_id, store=store)
        api.wait(run.run_id, timeout_s=20, poll_s=0.05, store=store)


# --------------------------------------------------------------------------- #
# events and artifacts                                                          #
# --------------------------------------------------------------------------- #

def test_events_and_artifacts_of_a_finished_run(store, fake):
    fake("supervise", duration=0.2)
    handle = api.submit(_job(), store=store)
    final = api.wait(handle.run_id, timeout_s=20, poll_s=0.05, store=store)
    assert final.run_status == "succeeded" and final.package_status == "complete"
    events = list(api.events(handle.run_id, store=store))
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert events[0].type == "stage_started" and events[-1].type == "run_finished"
    assert [e.seq for e in api.events(handle.run_id, 2, store=store)] == [e.seq for e in events[2:]]
    followed = list(api.events(handle.run_id, 0, follow=True, store=store))
    assert followed[-1].type == "run_finished"
    assert [a.path for a in api.artifacts(handle.run_id, store=store)] == ["contour.csv", "wall.step"]
    assert [a.path for a in api.artifacts(handle.run_id, role="table", store=store)] == ["contour.csv"]
    assert [a.path for a in api.artifacts(handle.run_id, component="regen", store=store)] == ["wall.step"]
    assert [a.path for a in api.artifacts(handle.run_id, subassembly="thrust_chamber",
                                          store=store)] == ["wall.step"]
    assert api.artifacts(handle.run_id, role="figure", component="regen", store=store) == []
    with pytest.raises(ValueError):
        api.artifacts(handle.run_id, role="picture", store=store)
    with pytest.raises(ValueError):
        api.artifacts(handle.run_id, component="nozzle_bell", store=store)
    with pytest.raises(ValueError):
        api.events(handle.run_id, -1, store=store)


# The real service with a deterministic, dependency-free job in place of the runner.
# A ready file confirms execution is inside the stage, past its banner, and the
# helper started by the job has installed its signal handler.
_SYNTHETIC_HOST = r'''
import os, subprocess, sys, time
from pathlib import Path
from lrekit.service import legacy, worker

def run(argv):
    out = Path(argv[-1])
    print("▸ Constructing contour", flush=True)
    (out / "contour.csv").write_text("completed fixture")
    banner = os.environ.get("STAGE_BANNER")
    if banner:
        print(banner, flush=True)
    if banner == "▸ Regen geometry":
        (out / "regen_3d.png").write_bytes(b"unfinished fixture")
    subprocess.Popen([sys.executable, "-s", "-c",
        "import signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); Path('ready').touch(); time.sleep(30)"])
    exit_mode = os.environ.get("STOP_MODE")
    if exit_mode:
        deadline = time.monotonic() + 3
        while not Path("ready").exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("synthetic helper did not start")
            time.sleep(0.02)
        if exit_mode == "crash":
            os._exit(33)
        (out / "summary.json").write_text("{}\n")
        return 0
    time.sleep(30)

worker.prepare_process = lambda path: None
legacy._import_runner_main = lambda: run
sys.exit(worker.execute(Path(sys.argv[1])))
'''

_SYNTHETIC_SUPERVISOR = f'''
import sys
from pathlib import Path
from lrekit.service import worker
worker._job_host_command = lambda path: [sys.executable, "-s", "-c", {_SYNTHETIC_HOST!r}, str(path)]
sys.exit(worker.supervise(Path(sys.argv[1])))
'''


@pytest.mark.parametrize("mode,expected", [("success", "succeeded"), ("crash", "failed")])
def test_job_host_exit_reclaims_the_worker_group(store, mode, expected):
    backend = LocalBackend(command=[sys.executable, "-s", "-c", _SYNTHETIC_SUPERVISOR],
                           env={"STOP_MODE": mode})
    handle = api.submit(_job(["--no-banner"]), store=store, backend=backend, tie_to_submitter=True)
    root = Path(handle.run_dir)
    assert api.wait(handle.run_id, store=store, poll_s=0.02, timeout_s=6).run_status == expected
    _wait_for(lambda: not _proc.group_pids(int(handle.native_id)), timeout_s=3,
              what="supervisor, job host and job helper to exit")
    assert (root / "ready").is_file()
    record = read_manifest(root)
    assert record.ended and record.backend.state == expected
    assert record.package_status == ("complete" if mode == "success" else "partial")
    artifacts = {artifact.path: artifact for artifact in api.artifacts(handle.run_id, store=store)}
    assert set(artifacts) == ({"contour.csv", "summary.json"} if mode == "success" else {"contour.csv"})
    assert artifacts["contour.csv"].component == "nozzle"
    for path, artifact in artifacts.items():
        digest, size = _io.sha256_file(root / "out" / path)
        assert (artifact.artifact_id, artifact.bytes) == (f"sha256:{digest}", size)
        assert artifact.status == ("complete" if mode == "success" else "partial")
    events = _events(root)
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert [event["payload"] for event in events if event["type"] == "artifact"] == [
        artifact.to_dict() for artifact in artifacts.values()]
    assert [event["payload"]["run_status"] for event in events if event["type"] == "run_finished"] == [expected]
    assert events[-1]["type"] == "run_finished"


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("banner,stage", [("▸ Sizing wall + channels", "S07.wall_sizing"),
                                           ("▸ Regen geometry", "S11.regen_cad")])
def test_cancel_mid_stage_reclaims_the_worker_group(store, banner, stage, hard):
    backend = LocalBackend(command=[sys.executable, "-s", "-c", _SYNTHETIC_SUPERVISOR],
                           env={"STAGE_BANNER": banner}, tie_to_submitter=True,
                           kill_grace_s=1, supervisor_finalise_s=1)
    previous = api.register_backend(backend)
    try:
        handle = api.submit(_job(["--no-banner"]), store=store)
        root = Path(handle.run_dir)
        _wait_for((root / "ready").exists, what="the job's child to start")
        assert [e["stage"] for e in _events(root) if e["type"] == "stage_started"][-1] == stage
        started = time.monotonic()
        api.cancel(handle.run_id, store=store, hard=hard)
        final = api.wait(handle.run_id, store=store, poll_s=0.02, timeout_s=5)
        assert final.run_status == "cancelled" and time.monotonic() - started < 5
        record = read_manifest(root)
        assert record.backend.extra["tie_to_pid"] == os.getpid()
        assert [s.id for s in record.stages if s.status == "cancelled"] == [stage]
        artifacts = {a.path: a.status for a in record.artifacts}
        assert artifacts["contour.csv"] == "complete"
        if stage == "S11.regen_cad":
            assert artifacts["regen_3d.png"] == "partial"
        _wait_for(lambda: not _proc.group_pids(int(handle.native_id)), timeout_s=3,
                  what="supervisor, job host and job helper to exit")
        events = _events(root)
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        for event_type in ("cancel_requested", "cancelled"):
            assert [e["stage"] for e in events if e["type"] == event_type] == [stage]
        assert events[-1]["type"] == "run_finished"
    finally:
        api.register_backend(previous, name="local")


def test_lost_submitter_reclaims_the_worker_group(store):
    """The submitting process exits mid-stage. The supervisor must finish without it."""
    submit = f"""
import sys, time
from pathlib import Path
from lrekit.service import api
from lrekit.service.backends.local import LocalBackend

backend = LocalBackend(command=[sys.executable, "-s", "-c", {_SYNTHETIC_SUPERVISOR!r}],
                       env={{"STAGE_BANNER": "▸ Sizing wall + channels"}}, kill_grace_s=1)
handle = api.submit({_job(["--no-banner"])!r}, store=sys.argv[1], backend=backend, tie_to_submitter=True)
while not (Path(handle.run_dir) / "ready").exists():
    time.sleep(0.02)
"""
    with subprocess.Popen([sys.executable, "-s", "-c", submit, str(store)],
                          env={**os.environ, "PYTHONPATH": str(SRC)}) as submitter:
        try:
            assert submitter.wait(15) == 0
        finally:
            if submitter.poll() is None:
                submitter.kill()
    root, = (store / "runs").iterdir()
    _wait_for(lambda: read_manifest(root).ended, timeout_s=5, what="submitter loss to be recorded")
    record = read_manifest(root)
    assert record.run_status == "failed" and record.error == f"submitter {submitter.pid} exited"
    assert json.loads((root / "CANCEL").read_text())["reason"] == "submitter_lost"
    _wait_for(lambda: not _proc.group_pids(int(record.backend.native_id)), timeout_s=3,
              what="the abandoned worker group to exit")


def test_unknown_runs_are_reported(store):
    missing = "20261212T153012Z-0123456789ab"
    for call in (lambda: api.status(missing, store=store), lambda: api.cancel(missing, store=store),
                 lambda: api.events(missing, store=store),
                 lambda: api.artifacts(missing, store=store)):
        with pytest.raises(UnknownRunError):
            call()
    run_paths(missing, store).create()                  # directory without a manifest yet
    with pytest.raises(UnknownRunError):
        api.status(missing, store=store)
    with pytest.raises(ValueError):
        api.status("../escape", store=store)


# --------------------------------------------------------------------------- #
# the real worker (slow: the job host imports the runner and JAX)               #
# --------------------------------------------------------------------------- #

@pytest.mark.slow
@pytest.mark.skipif(_proc_stubbed(), reason="lrekit.service._proc is still an M1 stub")
def test_real_worker_runs_a_rejected_argv_end_to_end(store):
    """Default command (``python -s -m lrekit.service.worker``) through submit -> wait.

    The runner rejects the argv at argparse, so the job host exits within
    seconds of importing it.  The supervisor fails a run whose worker imports
    a different ``lrekit`` than the submitter, so reaching the runner at all
    proves the isolation recipe.  Run under the shared watchdog.
    """

    previous = api.register_backend(LocalBackend(tie_to_submitter=True, kill_grace_s=5.0))
    try:
        handle = api.submit(_job(["--no-banner", "--not-a-runner-flag"]), store=store)
        assert handle.native_id is not None
        final = api.wait(handle.run_id, timeout_s=300, poll_s=0.5, store=store)
    finally:
        api.register_backend(previous, name="local")
    record = read_manifest(Path(handle.run_dir))
    assert final.run_status == "failed", (record.error, (Path(handle.run_dir) / "worker.stdio.log").read_text())
    assert "unrecognized arguments: --not-a-runner-flag" in record.error
    assert record.backend.native_id == handle.native_id and record.started_at and record.ended_at
    assert not any("lrekit_path" in w for w in record.warnings)
    failed = [s.id for s in record.stages if s.status == "failed"]
    assert failed and failed[0] in ("S02.resolve", "S03.thermo")
    types = [e["type"] for e in _events(handle.run_dir)]
    assert types[-1] == "run_finished" and "failed" in types
