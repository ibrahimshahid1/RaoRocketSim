"""End-to-end M1 driver: run the parity argfiles through ``api.submit`` on LocalBackend.

JOB_SERVICE_PLAN §8 M1 acceptance: "all 4 argfiles run via ``submit``; cancel
reaches ``cancelled`` in < 5 s at a boundary".  For each reference argfile
(``tests/service/parity/compare.PARITY_CASES``) the driver

1. builds a ``design_package`` :class:`~lrekit.service.record.JobDocument`
   whose ``legacy_argv`` is the ``@argfile`` expanded exactly as the runner
   would (``legacy.expand_argfiles`` relative to the repo root);
2. calls ``api.submit`` with a ``LocalBackend(tie_to_submitter=True)`` into a
   store the caller names (never ``builds/``), so the worker (a child process
   in its own session) is cancelled if this process dies;
3. waits for a terminal state while sampling the worker tree's physical
   footprint (``_proc.tree_footprint_bytes``, the watchdog's measure);
4. checks ``events.jsonl`` (strictly parsed, seq increasing, ``stage_started``
   forward-only in legacy stage order, ``run_finished`` last) and
   ``manifest.json`` (every artifact typed, its sha256/size equal to the file
   in ``out/``, every file in ``out/`` recorded);
5. compares the run directory with ``builds/_goldens/<sha>/<case>`` using the
   parity comparer (failure goldens gate on the failed stage and message).

The cancel scenario submits the full-engine argfile, tails the events, calls
``api.cancel`` when the N-th ``stage_started`` event appears and measures the
time to ``run_status == "cancelled"`` (``manifest.ended_at`` minus that
event's ``ts``, the measure ``api.cancel`` documents) for a soft cancel, and
optionally for a hard one.

Each run executes the real runner, so run the CLI under the heavy-run
watchdog, one case per invocation::

    PYTHONPATH=src python -m tests.service.e2e_submit run test_13kn_rao_bvp_flowfield \\
        --store /tmp/lrekit-e2e --json-out result.json
    PYTHONPATH=src python -m tests.service.e2e_submit cancel --store /tmp/lrekit-e2e

``tests/service/parity/test_e2e_submit.py`` wraps the same functions as
``parity``/``slow`` tests.  Importing this module loads no JAX, numpy or
CadQuery (STEP measurement imports CadQuery lazily, inside ``compare``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from lrekit.service import _proc, api
from lrekit.service import legacy as _legacy
from lrekit.service._io import sha256_file
from lrekit.service.backends.local import LocalBackend
from lrekit.service.events import read_events
from lrekit.service.manifest import ARTIFACT_ROLES, COMPONENTS
from lrekit.service.record import JobDocument, read_manifest
from lrekit.service.stage_ids import LEGACY_STAGE_ORDER, legacy_index
from lrekit.service.store import RunPaths
from tests.service.parity.compare import (
    CASES_BY_NAME,
    GOLDEN_FILENAME,
    PARITY_CASES,
    REPO_ROOT,
    compare,
    golden_dir,
    list_files,
)

__all__ = [
    "CANCEL_BOUNDARY_INDEX",
    "CANCEL_CASE",
    "CANCEL_TARGET_S",
    "CancelResult",
    "E2EResult",
    "check_artifacts",
    "check_events",
    "main",
    "run_cancel",
    "run_case",
    "submit_case",
]

#: Wall-clock budget of one run (plan §0: full engine about 4 min; measured 90 s).
RUN_TIMEOUT_S = 1800.0
#: The case the cancel scenario submits, and which ``stage_started`` it cancels at
#: (1 = S02.resolve, 2 = the second stage the banner bridge reports).
CANCEL_CASE = "lox_rp1_13kn_copper_316l_full_engine"
CANCEL_BOUNDARY_INDEX = 2
#: M1 acceptance: cancelled in under 5 s at a boundary.
CANCEL_TARGET_S = 5.0
#: Footprint sampling period of the driver's monitor thread.
SAMPLE_PERIOD_S = 0.5


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


class _FootprintSampler:
    """Background thread: peak physical footprint of a worker's process tree."""

    def __init__(self, period_s: float = SAMPLE_PERIOD_S) -> None:
        self.period_s = period_s
        self.peak_bytes = 0
        self._pid: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="e2e-footprint", daemon=True)

    def start(self, pid: int | None) -> None:
        self._pid = pid
        if pid is not None:
            self._thread.start()

    def _loop(self) -> None:
        assert self._pid is not None
        while not self._stop.wait(self.period_s):
            if not _proc.pid_alive(self._pid):
                return
            self.peak_bytes = max(self.peak_bytes, _proc.tree_footprint_bytes(self._pid))

    def stop(self) -> float:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        return round(self.peak_bytes / 1024 ** 3, 3)


@dataclass
class E2EResult:
    """What one ``submit`` → wait → compare round produced (all JSON-ready)."""

    case: str
    argfile: str
    expected_kind: str | None = None
    run_id: str | None = None
    run_dir: str | None = None
    run_status: str | None = None
    package_status: str | None = None
    error: str | None = None
    exit_code: int | None = None
    wall_s: float = 0.0
    peak_footprint_gb: float = 0.0
    parity_ok: bool = False
    parity: dict[str, Any] = field(default_factory=dict)
    events: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.parity_ok and not self.problems

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["ok"] = self.ok
        return doc


# --------------------------------------------------------------------------- #
# Checks on a finished run directory                                           #
# --------------------------------------------------------------------------- #

def check_events(run_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Strictly read ``events.jsonl`` and check its ordering rules.

    Returns ``(summary, problems)``.  Rules: seq strictly increasing from 1;
    ``stage_started`` stages unique and in ``LEGACY_STAGE_ORDER`` order (the
    banner bridge never moves the stage backwards); exactly one
    ``run_finished`` and it is the last event; a ``stage_finished`` for every
    stage that started.
    """

    problems: list[str] = []
    path = Path(run_dir) / "events.jsonl"
    try:
        events = list(read_events(path, 0, follow=False))
    except (OSError, ValueError) as exc:
        return {"count": 0}, [f"events.jsonl unreadable: {type(exc).__name__}: {exc}"]
    seqs = [e.seq for e in events]
    if seqs and seqs[0] != 1:
        problems.append(f"first seq is {seqs[0]}, not 1")
    if any(b <= a for a, b in zip(seqs, seqs[1:])):
        problems.append("seq is not strictly increasing")
    gaps = sum(1 for a, b in zip(seqs, seqs[1:]) if b > a + 1)
    started = [e.stage for e in events if e.type == "stage_started"]
    if len(set(started)) != len(started):
        problems.append(f"a stage started twice: {started}")
    order = [legacy_index(s) for s in started]
    if order != sorted(order):
        problems.append(f"stage_started out of legacy order: {started}")
    finished = {e.stage for e in events if e.type == "stage_finished"}
    unfinished = [s for s in started if s not in finished]
    if unfinished:
        problems.append(f"stages started but never finished: {unfinished}")
    run_finished = [i for i, e in enumerate(events) if e.type == "run_finished"]
    if len(run_finished) != 1 or run_finished[0] != len(events) - 1:
        problems.append(f"run_finished must be the single last event (positions {run_finished} of {len(events)})")
    by_type: dict[str, int] = {}
    for event in events:
        by_type[event.type] = by_type.get(event.type, 0) + 1
    summary = {
        "count": len(events),
        "last_seq": seqs[-1] if seqs else 0,
        "seq_gaps": gaps,
        "by_type": dict(sorted(by_type.items())),
        "stage_started": started,
        "corrective_stage_finished": sum(1 for e in events if e.type == "stage_finished"
                                         and e.payload.get("corrective")),
        "first_ts": events[0].ts if events else None,
        "last_ts": events[-1].ts if events else None,
        "run_finished": events[-1].payload if events and events[-1].type == "run_finished" else None,
    }
    return summary, problems


def check_artifacts(run_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Check that ``manifest.json`` types and hashes every file in ``out/``.

    Every artifact must have a role in ``ARTIFACT_ROLES``, a component in
    ``COMPONENTS`` (or none), a non-empty format, and a sha256/size equal to
    the file on disk; the recorded paths must equal the files under ``out/``.
    """

    problems: list[str] = []
    root = Path(run_dir)
    record = read_manifest(root)
    out_dir = root / "out"
    on_disk = list_files(out_dir) if out_dir.is_dir() else []
    recorded = [a.path for a in record.artifacts]
    if sorted(recorded) != sorted(on_disk):
        missing = sorted(set(on_disk) - set(recorded))
        extra = sorted(set(recorded) - set(on_disk))
        problems.append(f"manifest artifacts != out/ files (unrecorded {missing[:5]}, absent {extra[:5]})")
    roles: dict[str, int] = {}
    components: dict[str, int] = {}
    formats: dict[str, int] = {}
    sha_checked = 0
    for artifact in record.artifacts:
        roles[artifact.role] = roles.get(artifact.role, 0) + 1
        components[str(artifact.component)] = components.get(str(artifact.component), 0) + 1
        formats[artifact.format] = formats.get(artifact.format, 0) + 1
        if artifact.role not in ARTIFACT_ROLES:
            problems.append(f"{artifact.path}: role {artifact.role!r} not in the vocabulary")
        if artifact.component is not None and artifact.component not in COMPONENTS:
            problems.append(f"{artifact.path}: component {artifact.component!r} not in the vocabulary")
        if not artifact.format:
            problems.append(f"{artifact.path}: empty format")
        path = out_dir / artifact.path
        if not path.is_file():
            continue
        digest, size = sha256_file(path)
        if digest != artifact.sha256:
            problems.append(f"{artifact.path}: sha256 does not match the file")
        elif size != artifact.bytes:
            problems.append(f"{artifact.path}: bytes {artifact.bytes} != {size}")
        else:
            sha_checked += 1
    summary = {
        "count": len(record.artifacts),
        "files_in_out": len(on_disk),
        "sha256_verified": sha_checked,
        "roles": dict(sorted(roles.items())),
        "components": dict(sorted(components.items())),
        "formats": dict(sorted(formats.items())),
        "other_role": roles.get("other", 0),
        "subassemblies": {m.key: len(m.members) for m in record.subassemblies},
    }
    return summary, problems


# --------------------------------------------------------------------------- #
# Submit and wait                                                              #
# --------------------------------------------------------------------------- #

def _backend() -> LocalBackend:
    # Tied: the worker cancels itself if this driver dies (the watchdog's
    # killpg does not reach a worker in its own session).
    return LocalBackend(tie_to_submitter=True)


def submit_case(name: str, *, store: Path, label: str | None = None) -> api.RunHandle:
    """``api.submit`` of a ``design_package`` job whose argv is ``@<argfile>`` expanded."""

    case = CASES_BY_NAME[name]
    tokens, argfiles = _legacy.expand_argfiles([f"@{case.argfile}"], cwd=REPO_ROOT)
    job = JobDocument("engine", workflow="design_package", legacy_argv=tuple(tokens),
                      argfiles=tuple(argfiles), submit_cwd=str(REPO_ROOT),
                      label=label or f"e2e:{name}")
    return api.submit(job, backend=_backend(), store=store, tie_to_submitter=True)


def _supervisor_pid(handle: api.RunHandle) -> int | None:
    try:
        return int(handle.native_id) if handle.native_id else None
    except ValueError:
        return None


def run_case(name: str, *, store: Path, timeout_s: float = RUN_TIMEOUT_S,
             poll_s: float = 0.25, golden: Path | None = None) -> E2EResult:
    """Submit one parity argfile, wait for a terminal state, check and compare it."""

    case = CASES_BY_NAME[name]
    result = E2EResult(case=name, argfile=case.argfile)
    golden = golden if golden is not None else golden_dir(name)
    if (golden / GOLDEN_FILENAME).is_file():
        result.expected_kind = json.loads((golden / GOLDEN_FILENAME).read_text())["outcome"]["kind"]
    else:
        result.problems.append(f"no golden at {golden}")
    sampler = _FootprintSampler()
    started = time.monotonic()
    handle = submit_case(name, store=store)
    result.run_id, result.run_dir = handle.run_id, handle.run_dir
    sampler.start(_supervisor_pid(handle))
    try:
        final = api.wait(handle.run_id, timeout_s=timeout_s, poll_s=poll_s, store=store)
    except TimeoutError as exc:
        result.problems.append(str(exc))
        api.cancel(handle.run_id, hard=True, store=store)
        final = api.wait(handle.run_id, timeout_s=60, poll_s=poll_s, store=store)
    finally:
        result.wall_s = round(time.monotonic() - started, 2)
        result.peak_footprint_gb = sampler.stop()
    result.run_status, result.package_status, result.error = (
        final.run_status, final.package_status, final.error)
    result.stages = {s.id: s.status for s in final.stages}
    run_dir = Path(handle.run_dir)
    record = read_manifest(run_dir)
    result.exit_code = record.exit_code
    result.events, problems = check_events(run_dir)
    result.problems += problems
    result.artifacts, problems = check_artifacts(run_dir)
    result.problems += problems
    if result.expected_kind is not None:
        expected_status = {"success": "succeeded", "failure": "failed"}[result.expected_kind]
        if final.run_status != expected_status:
            result.problems.append(f"run_status {final.run_status!r}, golden expects {expected_status!r}")
        report = compare(golden, run_dir)
        result.parity_ok = report.ok
        result.parity = report.to_dict()
    return result


# --------------------------------------------------------------------------- #
# Cancel                                                                       #
# --------------------------------------------------------------------------- #

@dataclass
class CancelResult:
    """Timings of one cancel at a stage boundary (seconds; JSON-ready)."""

    case: str
    hard: bool
    boundary_index: int
    boundary_stage: str | None = None
    run_id: str | None = None
    run_dir: str | None = None
    run_status: str | None = None
    stage_statuses: dict[str, str] = field(default_factory=dict)
    #: manifest.ended_at minus the boundary stage_started ts (api.cancel's measure).
    ended_minus_boundary_s: float | None = None
    #: wall time from the api.cancel call to the first status poll that saw a terminal state.
    cancel_call_to_terminal_s: float | None = None
    #: boundary stage_started ts -> the moment this driver saw it (tail latency).
    boundary_seen_lag_s: float | None = None
    #: cancel_requested event ts minus the cancel call (job host noticed).
    cancel_noticed_s: float | None = None
    cancelled_event_stage: str | None = None
    #: the stage the split marked ``cancelled`` (the one in flight when noticed)
    cancelled_stage: str | None = None
    wall_s: float = 0.0
    peak_footprint_gb: float = 0.0
    events: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (not self.problems and self.run_status == "cancelled"
                and self.ended_minus_boundary_s is not None
                and self.ended_minus_boundary_s < CANCEL_TARGET_S)

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["ok"] = self.ok
        return doc


def run_cancel(*, store: Path, hard: bool = False, case: str = CANCEL_CASE,
               boundary_index: int = CANCEL_BOUNDARY_INDEX,
               timeout_s: float = RUN_TIMEOUT_S) -> CancelResult:
    """Submit *case*, cancel at its *boundary_index*-th ``stage_started``, time the stop."""

    result = CancelResult(case=case, hard=hard, boundary_index=boundary_index)
    sampler = _FootprintSampler()
    started = time.monotonic()
    handle = submit_case(case, store=store, label=f"e2e-cancel:{case}")
    result.run_id, result.run_dir = handle.run_id, handle.run_dir
    sampler.start(_supervisor_pid(handle))
    paths = RunPaths(Path(store), handle.run_id)
    boundary_ts: float | None = None
    cancel_called_at: float | None = None      # wall clock (time.time())
    deadline = time.monotonic() + timeout_s
    try:
        # Tail like the API's SSE stream: follow until run_finished.
        n_started = 0
        for event in read_events(paths.events, 0, follow=True, poll_s=0.02):
            if event.type == "stage_started" and cancel_called_at is None:
                n_started += 1
                if n_started == boundary_index:
                    now = time.time()
                    boundary_ts = _parse_ts(event.ts)
                    result.boundary_stage = event.stage
                    result.boundary_seen_lag_s = round(now - boundary_ts, 3) if boundary_ts else None
                    cancel_called_at = time.time()
                    api.cancel(handle.run_id, hard=hard, store=store)
                    break
            if time.monotonic() > deadline:
                result.problems.append("timed out waiting for the boundary")
                break
        if cancel_called_at is None:
            result.problems.append(f"the run ended before stage_started #{boundary_index}")
        # Poll status (which also ends a lost worker) until terminal.
        terminal_seen: float | None = None
        while time.monotonic() < deadline:
            current = api.status(handle.run_id, store=store)
            if current.run_status in ("succeeded", "failed", "cancelled", "blocked"):
                terminal_seen = time.time()
                break
            time.sleep(0.02)
        if terminal_seen is None:
            result.problems.append("run never reached a terminal state")
            api.cancel(handle.run_id, hard=True, store=store)
            api.wait(handle.run_id, timeout_s=120, store=store)
        elif cancel_called_at is not None:
            result.cancel_call_to_terminal_s = round(terminal_seen - cancel_called_at, 3)
    finally:
        result.wall_s = round(time.monotonic() - started, 2)
        result.peak_footprint_gb = sampler.stop()
    record = read_manifest(paths.root)
    result.run_status = record.run_status
    result.stage_statuses = {s.id: s.status for s in record.stages if s.status != "pending"}
    ended = _parse_ts(record.ended_at)
    if ended is not None and boundary_ts is not None:
        result.ended_minus_boundary_s = round(ended - boundary_ts, 3)
    for event in read_events(paths.events, 0, follow=False):
        if event.type == "cancel_requested" and cancel_called_at is not None:
            ts = _parse_ts(event.ts)
            result.cancel_noticed_s = round(ts - cancel_called_at, 3) if ts else None
        if event.type == "cancelled":
            result.cancelled_event_stage = event.stage
    result.events, problems = check_events(paths.root)
    result.problems += problems
    result.artifacts, problems = check_artifacts(paths.root)
    result.problems += problems
    if record.run_status != "cancelled":
        result.problems.append(f"run_status {record.run_status!r}, expected 'cancelled'")
    else:
        result.problems += _cancelled_stage_problems(record.stages, result.boundary_stage)
    result.cancelled_stage = next((s.id for s in record.stages if s.status == "cancelled"), None)
    return result


def _cancelled_stage_problems(stages: Sequence[Any], boundary: str | None) -> list[str]:
    """The stage split of a cancelled run: one ``cancelled`` stage, at or after *boundary*.

    The cancel is attributed to the stage in flight when the job host
    noticed it: the boundary stage itself, or a later one when the runner
    crossed the next banner within the watcher's poll (S04.performance ->
    S05.contour takes about 1 ms).  Stages before it must not be blocked
    or cancelled, stages after it must be blocked or skipped.
    """

    cancelled = [s.id for s in stages if s.status == "cancelled"]
    if len(cancelled) != 1:
        return [f"expected exactly one cancelled stage, got {cancelled}"]
    at = cancelled[0]
    problems: list[str] = []
    if boundary is not None and legacy_index(at) < legacy_index(boundary):
        problems.append(f"cancelled stage {at} precedes the boundary {boundary}")
    for stage in stages:
        if stage.id not in LEGACY_STAGE_ORDER or stage.id == at:
            continue
        before = legacy_index(stage.id) < legacy_index(at)
        if before and stage.status in ("blocked", "cancelled", "pending", "running"):
            problems.append(f"{stage.id} before the cancelled stage is {stage.status!r}")
        if not before and stage.status not in ("blocked", "skipped"):
            problems.append(f"{stage.id} after the cancelled stage is {stage.status!r}")
    return problems


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def _default_store() -> Path:
    return Path(os.environ.get("LREKIT_E2E_STORE") or "/tmp/lrekit-e2e-store")


def main(argv: Sequence[str] | None = None) -> int:
    """``run CASE...`` / ``cancel [--hard]``; prints one JSON document; exit 0 when all ok."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="submit, wait, check and compare parity cases")
    run_p.add_argument("cases", nargs="+", choices=[c.name for c in PARITY_CASES] + ["all"])
    cancel_p = sub.add_parser("cancel", help="cancel the full-engine run at a stage boundary")
    cancel_p.add_argument("--hard", action="store_true")
    cancel_p.add_argument("--boundary-index", type=int, default=CANCEL_BOUNDARY_INDEX)
    for p in (run_p, cancel_p):
        p.add_argument("--store", type=Path, default=None,
                       help="app store root (default $LREKIT_E2E_STORE or /tmp/lrekit-e2e-store)")
        p.add_argument("--json-out", type=Path, default=None)
        p.add_argument("--timeout", type=float, default=RUN_TIMEOUT_S)
    args = parser.parse_args(argv)
    store = (args.store or _default_store()).resolve()
    parts = store.parts
    if any(a == "builds" and b.startswith("_archive") for a, b in zip(parts, parts[1:])):
        parser.error("refusing a store inside builds/_archive* (read-only reference builds)")
    store.mkdir(parents=True, exist_ok=True)
    if args.cmd == "run":
        names = [c.name for c in PARITY_CASES] if "all" in args.cases else args.cases
        results = [run_case(name, store=store, timeout_s=args.timeout).to_dict() for name in names]
        doc: Any = results
        ok = all(r["ok"] for r in results)
    else:
        result = run_cancel(store=store, hard=args.hard, boundary_index=args.boundary_index,
                            timeout_s=args.timeout)
        doc = result.to_dict()
        ok = result.ok
    text = json.dumps(doc, indent=2, default=repr)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
