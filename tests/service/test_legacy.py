"""Legacy adapter behaviour (IBR-50, plan §3 Step 1): argfiles, inputs, resources, run, split.

Fast unit tests.  The runner is never imported: ``run_legacy`` gets a fake
``runner_main`` and a fake banner bridge, the cancel token is a stand-in, and
the argfile parity test executes the runner's own ``_expand_arg_files``
source (extracted with ``ast``) without importing ``runner.py`` (which would
import JAX).  Real builds are read only when the archive is present.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import shlex
import time
import sys
from pathlib import Path

import pytest

import lrekit
from lrekit.service import events as events_module
from lrekit.service import legacy
from lrekit.service._io import utc_now_iso
from lrekit.service.cancel import CancelledError, CancelRequest
from lrekit.service.events import Event, match_banner, match_error_hint
from lrekit.service.legacy import (
    LegacyOutcome,
    estimate_resources,
    expand_argfiles,
    run_legacy,
    split_stages,
    stage_corrections,
    stage_inputs,
    synthesise_outcome,
    unrequested_cancel_error,
)
from lrekit.service.record import JobDocument, StageRecord
from lrekit.service.stage_ids import INITIAL_STAGE, LEGACY_RUNNER_STAGES, legacy_index
from lrekit.service.store import RunPaths

SRC = Path(lrekit.__file__).resolve().parent.parent
REPO = SRC.parent
ARGFILES = sorted((REPO / "examples" / "cli").glob("*.args"))
REFERENCE = REPO.parent.parent.parent / "builds" / "_archive_2026-11-05" / "tests" / "13kn_sl_full"
if not REFERENCE.is_dir():  # main checkout (not a worktree)
    REFERENCE = REPO / "builds" / "_archive_2026-11-05" / "tests" / "13kn_sl_full"
RUN_ID = "20261212T153012Z-0123456789ab"
TS = "2026-12-12T15:30:12.123456Z"


# --------------------------------------------------------------------------- #
# expand_argfiles                                                               #
# --------------------------------------------------------------------------- #

def _runner_expand():
    """The runner's ``_expand_arg_files``, executed from source (no runner import)."""

    tree = ast.parse((SRC / "lrekit" / "application" / "runner.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_expand_arg_files")
    namespace = {"Path": Path, "shlex": shlex}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "runner.py", "exec"), namespace)
    return namespace["_expand_arg_files"]


@pytest.mark.parametrize("argfile", ARGFILES, ids=lambda p: p.stem)
def test_expand_argfiles_matches_the_runner_on_the_parity_argfiles(argfile):
    tokens, refs = expand_argfiles([f"@examples/cli/{argfile.name}", "--out", "x"], cwd=REPO)
    assert tokens == _runner_expand()([f"@{argfile}", "--out", "x"])
    assert len(refs) == 1 and refs[0].given == f"examples/cli/{argfile.name}"
    assert refs[0].resolved == str(argfile.resolve())
    assert refs[0].sha256 == legacy.sha256_bytes(argfile.read_bytes())


def test_expand_argfiles_nested_relative_quoting_and_explicit_cwd(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "top.args").write_text(
        "# comment line\n--pc 3e6   # trailing comment\n\n@sub/inner.args\n--label 'two words'\n",
        encoding="utf-8")
    (tmp_path / "sub" / "inner.args").write_text("--epsilon 10\n@leaf.args\n", encoding="utf-8")
    (tmp_path / "sub" / "leaf.args").write_text('--note "a # not a comment"\n', encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)          # the process cwd must not matter
    tokens, refs = expand_argfiles(["--no-banner", "@top.args"], cwd=tmp_path)
    assert tokens == ["--no-banner", "--pc", "3e6", "--epsilon", "10",
                      "--note", "a # not a comment", "--label", "two words"]
    assert [r.given for r in refs] == ["top.args", "sub/inner.args", "leaf.args"]
    monkeypatch.chdir(tmp_path)           # the runner resolves against the process cwd
    assert tokens == _runner_expand()(["--no-banner", "@top.args"])


def test_expand_argfiles_errors_use_the_runner_messages(tmp_path):
    with pytest.raises(ValueError, match="could not read argument file @"):
        expand_argfiles(["@missing.args"], cwd=tmp_path)
    (tmp_path / "loop.args").write_text("@loop.args\n", encoding="utf-8")
    with pytest.raises(ValueError, match="recursive argument file include: @"):
        expand_argfiles(["@loop.args"], cwd=tmp_path)
    (tmp_path / "bad.args").write_text("--pc 3e6\n--label 'unterminated\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"could not parse argument file @.*bad\.args:2"):
        expand_argfiles(["@bad.args"], cwd=tmp_path)
    assert expand_argfiles(["@", "--x"], cwd=tmp_path) == (["@", "--x"], [])


# --------------------------------------------------------------------------- #
# stage_inputs                                                                  #
# --------------------------------------------------------------------------- #

def test_stage_inputs_copies_rewrites_and_records(tmp_path):
    submit = tmp_path / "submit"
    (submit / "tables").mkdir(parents=True)
    (submit / "tables" / "cp table.json").write_text('{"cp": 1}', encoding="utf-8")
    evidence = tmp_path / "ev.json"
    evidence.write_text("{}", encoding="utf-8")
    paths = RunPaths(tmp_path / "store", RUN_ID).create()
    argv = ["--no-banner", "--frozen-gas-table", "tables/cp table.json",
            f"--release-evidence-manifest={evidence}", "--mdo-chamber-property-table", "catalog"]
    staged, refs = stage_inputs(argv, cwd=submit, run_dir=paths.root)
    assert [r.flag for r in refs] == ["--frozen-gas-table", "--release-evidence-manifest"]
    first, second = refs
    assert first.given == "tables/cp table.json"
    assert first.source == str(submit / "tables" / "cp table.json")
    assert first.path == f"inputs/{first.sha256[:12]}-cp_table.json"
    assert second.source == str(evidence) and second.given == str(evidence)
    assert staged == ["--no-banner", "--frozen-gas-table", first.path,
                      f"--release-evidence-manifest={second.path}",
                      "--mdo-chamber-property-table", "catalog"]
    assert (paths.root / first.path).read_text(encoding="utf-8") == '{"cp": 1}'
    assert legacy.sha256_bytes((paths.root / second.path).read_bytes()) == second.sha256
    assert sorted(p.name for p in paths.inputs.iterdir()) == sorted(
        [Path(first.path).name, Path(second.path).name])        # no staging leftovers
    job = JobDocument("engine", workflow="design_package", legacy_argv=tuple(staged),
                      inputs=tuple(refs), submit_cwd=str(submit))
    assert job.inputs == tuple(refs)


def test_stage_inputs_refuses_missing_files_and_directories(tmp_path):
    paths = RunPaths(tmp_path / "store", RUN_ID).create()
    with pytest.raises(ValueError, match="--frozen-gas-table"):
        stage_inputs(["--frozen-gas-table", "nope.json"], cwd=tmp_path, run_dir=paths.root)
    (tmp_path / "adir").mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        stage_inputs(["--release-evidence-manifest=adir"], cwd=tmp_path, run_dir=paths.root)
    assert not paths.inputs.exists()
    # nothing to stage: untouched, no inputs/ directory
    argv = ["--pc", "3e6", "--frozen-gas-table"]           # dangling flag: argparse reports it
    assert stage_inputs(argv, cwd=tmp_path, run_dir=paths.root) == (argv, [])
    assert not paths.inputs.exists()


# --------------------------------------------------------------------------- #
# estimate_resources                                                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("stem, mem_gb, walltime_s", [
    ("lox_rp1_13kn_copper_316l_full_engine", 6.0, 3600),   # --electric-pump: pump CAD defaults to auto
    ("test_13kn_movable_pintle", 6.0, 3600),               # --injector pintle: injector CAD auto
    ("test_13kn_rao_bvp_flowfield", 3.0, 1800),
    ("test_13kn_sealevel_regen_allstl", 12.0, 3600),       # --regen-brep
])
def test_estimate_resources_for_the_parity_argfiles(stem, mem_gb, walltime_s):
    tokens, _ = expand_argfiles([f"@examples/cli/{stem}.args"], cwd=REPO)
    request = estimate_resources(tokens)
    assert (request.cpus, request.mem_gb, request.walltime_s) == (1, mem_gb, walltime_s)


@pytest.mark.parametrize("argv, mem_gb, walltime_s", [
    ([], 2.0, 1800),
    (["--electric-pump", "--pump-cad", "none"], 2.0, 1800),
    (["--electric-pump", "--no-electric-pump"], 2.0, 1800),
    (["--engine-assembly"], 6.0, 3600),
    (["--complete-package"], 6.0, 3600),
    (["--cad=step"], 6.0, 3600),
    (["--cad", "step", "--cad", "none"], 2.0, 1800),     # last occurrence wins
    (["--injector", "pintle", "--injector-cad", "none"], 2.0, 1800),
    (["--contour-method=rao-bvp"], 3.0, 1800),
    (["--contour-method", "rao-bvp", "--regen-brep"], 12.0, 3600),
    # abbreviations count as the flag argparse expands them to (review 2026-12-13)
    (["--regen-b"], 12.0, 3600),
    (["--regen", "--regen-br"], 12.0, 3600),
    (["--regen"], 2.0, 1800),                            # exact flag, not --regen-brep
    (["--engine-ass"], 6.0, 3600),
    (["--complete-p"], 6.0, 3600),
    (["--electric-p"], 6.0, 3600),                       # pump CAD defaults to auto
    (["--electric-pump", "--no-electric"], 2.0, 1800),
    (["--electric-pump", "--pump-c=none"], 2.0, 1800),
    (["--injector", "pintle", "--injector-c", "none"], 2.0, 1800),
    (["--inj", "pintle"], 2.0, 1800),                    # --injector or --injector-cad: ambiguous
    (["--contour-m", "rao-bvp"], 3.0, 1800),
    (["--contour-meth=rao-bvp"], 3.0, 1800),
    (["--c"], 2.0, 1800),                                # ambiguous: argparse rejects it
])
def test_estimate_resources_tiers(argv, mem_gb, walltime_s):
    request = estimate_resources(argv)
    assert (request.mem_gb, request.walltime_s) == (mem_gb, walltime_s)


# --------------------------------------------------------------------------- #
# run_legacy                                                                    #
# --------------------------------------------------------------------------- #

class RecordingSink:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def emit(self, type, *, stage=None, payload=None):
        event = Event(RUN_ID, len(self.events) + 1, utc_now_iso(), type, stage, payload or {})
        self.events.append(event)
        return event


class _LineWriter(io.TextIOBase):
    def __init__(self, bridge, stream):
        self.bridge, self.stream, self.buffer_text = bridge, stream, ""

    def writable(self):
        return True

    def write(self, text):
        self.buffer_text += text
        while "\n" in self.buffer_text:
            line, self.buffer_text = self.buffer_text.split("\n", 1)
            self.bridge.feed(line, stream=self.stream)
        return len(text)

    def flush(self):
        if self.buffer_text:
            self.bridge.feed(self.buffer_text, stream=self.stream)
            self.buffer_text = ""


class FakeBridge:
    """BannerBridge stand-in: replaces sys.stdout/sys.stderr (no fd redirection)."""

    def __init__(self, sink, log_path, *, initial_stage=INITIAL_STAGE, cancel=None, **options):
        self.sink, self.log_path, self.cancel, self.options = sink, Path(log_path), cancel, options
        self.current_stage = initial_stage
        self.stages_seen = (initial_stage,)
        self.failure_hint = None
        self.tail: list[tuple[str, str]] = []
        self.attached = False

    @property
    def tail_lines(self):
        return tuple(self.tail[-50:])

    def attach(self):
        self.saved = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _LineWriter(self, "stdout"), _LineWriter(self, "stderr")
        self.attached = True
        return self

    def detach(self):
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = self.saved
        self.attached = False

    def feed(self, line, *, stream="stdout"):
        self.tail.append((stream, line))
        stage = match_banner(line) if stream == "stdout" else None
        if stage and legacy_index(stage) > legacy_index(self.current_stage):
            self.current_stage = stage
            self.stages_seen += (stage,)
        hint = match_error_hint(line)
        if hint:
            self.failure_hint = (hint, line)
        return []


class FakeCancel:
    """CancelToken stand-in: ``arm`` records its callbacks; *late* is raised on exit."""

    def __init__(self, late: BaseException | None = None) -> None:
        self.late = late
        self.armed = 0
        self.on_request = None

    def arm(self, *, current_stage, on_request, poll_s=0.25):
        @contextlib.contextmanager
        def armed():
            self.armed += 1
            self.on_request = on_request
            self.current_stage = current_stage
            yield
            if self.late is not None:
                raise self.late
        return armed()


@pytest.fixture
def bridge(monkeypatch):
    created: list[FakeBridge] = []

    def make(*args, **kwargs):
        created.append(FakeBridge(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(events_module, "BannerBridge", make)
    return created


@pytest.fixture
def run(tmp_path):
    paths = RunPaths(tmp_path / "store", RUN_ID).create()
    job = JobDocument("engine", workflow="design_package",
                      legacy_argv=("--no-banner", "--pc", "3e6", "--out", "builds/x"))
    return job, paths


def _out_dir(argv):
    return Path(argv[len(argv) - 1 - argv[::-1].index("--out") + 1])


def test_run_legacy_success_passes_out_argv_stdin_and_restores(run, bridge):
    job, paths = run
    seen = {}
    saved_argv, saved_stdin = sys.argv, sys.stdin

    def main(argv):
        seen["argv"], seen["sys_argv"], seen["stdin"] = list(argv), list(sys.argv), sys.stdin.read()
        print("▸ Performance  (frozen)")
        print("▸ Constructing contour")
        (_out_dir(argv) / "summary.json").write_text('{"wall_geometry": {}}', encoding="utf-8")
        print("▸ Done")
        return 0

    sink, cancel = RecordingSink(), FakeCancel()
    outcome = run_legacy(job, paths, sink=sink, cancel=cancel, runner_main=main)
    assert seen["argv"] == [*job.legacy_argv, "--out", str(paths.out)]   # appended --out wins
    assert seen["sys_argv"] == ["lrekit", *seen["argv"]]
    assert seen["stdin"] == ""
    assert sys.argv is saved_argv and sys.stdin is saved_stdin
    assert not bridge[0].attached and cancel.armed == 1
    assert bridge[0].cancel is cancel and bridge[0].log_path == paths.log    # boundary checks
    assert outcome.succeeded and outcome.exit_code == 0 and outcome.summary_present
    assert outcome.stages_seen == ("S02.resolve", "S04.performance", "S05.contour", "S14.summary")
    assert outcome.last_stage == "S14.summary"
    assert outcome.failed_stage is None and outcome.error is None


def test_run_legacy_handled_failure_takes_the_runner_message(run, bridge):
    job, paths = run

    def main(argv):
        print("▸ Constructing contour")
        print("    contour failed the export gate; no contour or CAD artifacts were written.")
        return 2

    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=FakeCancel(), runner_main=main)
    assert (outcome.exit_code, outcome.hint_stage, outcome.failed_stage) == (2, "S05.contour", "S05.contour")
    assert outcome.error == "contour failed the export gate; no contour or CAD artifacts were written."
    assert not outcome.summary_present


def test_run_legacy_argparse_exit_is_attributed_by_hint(run, bridge):
    job, paths = run

    def main(argv):
        print("usage: lrekit [-h] ...", file=sys.stderr)
        print("lrekit: error: --target-thrust must be positive", file=sys.stderr)
        raise SystemExit(2)

    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=FakeCancel(), runner_main=main)
    assert (outcome.exit_code, outcome.hint_stage, outcome.failed_stage) == (2, "S03.thermo", "S03.thermo")
    assert outcome.error == "lrekit: error: --target-thrust must be positive"


@pytest.mark.parametrize("code, exit_code, error", [
    (None, 0, None),
    (0, 0, None),
    (3, 3, "runner exited with status 3"),
    ("fatal: no such propellant", 2, "fatal: no such propellant"),
])
def test_run_legacy_system_exit_codes(run, bridge, code, exit_code, error):
    job, paths = run

    def main(argv):
        raise SystemExit(code)

    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=FakeCancel(), runner_main=main)
    assert outcome.exit_code == exit_code and outcome.error == error


def test_run_legacy_exception_records_type_message_and_traceback(run, bridge):
    job, paths = run

    def main(argv):
        print("▸ Constructing contour")
        raise ValueError("eps 4.524 is outside the SP-125 chart domain")

    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=FakeCancel(), runner_main=main)
    assert outcome.exit_code is None
    assert outcome.exception == outcome.error == "ValueError: eps 4.524 is outside the SP-125 chart domain"
    assert outcome.failed_stage == "S05.contour"
    stderr = [line for stream, line in bridge[0].tail if stream == "stderr"]
    assert stderr[0].startswith("Traceback") and "ValueError" in stderr[-1]


def test_run_legacy_signal_cancel_emits_cancel_requested(run, bridge):
    job, paths = run

    def main(argv):
        print("▸ Constructing contour")
        raise CancelledError("sigterm", "S05.contour")

    sink = RecordingSink()
    outcome = run_legacy(job, paths, sink=sink, cancel=FakeCancel(), runner_main=main)
    assert outcome.cancelled and outcome.cancel_trigger == "sigterm"
    assert outcome.exit_code is None and outcome.exception is None and outcome.error is None
    assert outcome.failed_stage == "S05.contour" and not outcome.succeeded
    requested = [e for e in sink.events if e.type == "cancel_requested"]
    assert len(requested) == 1
    assert requested[0].stage == "S05.contour"
    assert requested[0].payload == {"hard": True, "reason": None, "trigger": "sigterm"}


def test_run_legacy_file_cancel_is_reported_once_by_the_watcher_callback(run, bridge):
    job, paths = run
    cancel = FakeCancel()

    def main(argv):
        cancel.on_request(CancelRequest(TS), "cancel_file")
        raise CancelledError("cancel_file", "S02.resolve", "user")

    sink = RecordingSink()
    outcome = run_legacy(job, paths, sink=sink, cancel=cancel, runner_main=main)
    assert outcome.cancel_trigger == "cancel_file"
    requested = [e.payload for e in sink.events if e.type == "cancel_requested"]
    assert requested == [{"hard": False, "reason": "user", "trigger": "cancel_file"}]


@pytest.mark.parametrize("returned, succeeded", [(0, True), (2, False)])
def test_run_legacy_late_cancel_does_not_override_a_finished_run(run, bridge, returned, succeeded):
    """The watcher can fire after main returned but before arm disarmed: the result stands."""

    job, paths = run
    cancel = FakeCancel(late=CancelledError("cancel_file", "S14.summary", "user"))
    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=cancel,
                         runner_main=lambda argv: returned)
    assert outcome.exit_code == returned and not outcome.cancelled
    assert outcome.succeeded is succeeded


def test_run_legacy_import_failure_and_cancel_during_import(run, bridge, monkeypatch):
    job, paths = run

    def broken():
        raise ImportError("No module named 'jax'")

    monkeypatch.setattr(legacy, "_import_runner_main", broken)
    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=FakeCancel())
    assert outcome.exception == outcome.error == "ImportError: No module named 'jax'"

    def interrupted():
        raise CancelledError("sigterm")

    monkeypatch.setattr(legacy, "_import_runner_main", interrupted)
    outcome = run_legacy(job, paths, sink=RecordingSink(), cancel=FakeCancel())
    assert outcome.cancelled and outcome.cancel_trigger == "sigterm"


# --------------------------------------------------------------------------- #
# split_stages                                                                  #
# --------------------------------------------------------------------------- #

def _events(*specs):
    """``(type, stage, ts_second[, payload])`` -> Events with increasing seq."""

    out = []
    for seq, spec in enumerate(specs, start=1):
        type_, stage, second = spec[:3]
        payload = spec[3] if len(spec) > 3 else ({"status": "succeeded", "provisional": True}
                                                if type_ == "stage_finished" else {})
        out.append(Event(RUN_ID, seq, f"2026-12-12T15:30:{second:02d}.000000Z", type_, stage, payload))
    return out


def _statuses(stages):
    return {s.id: s.status for s in stages}


def _outcome(**changes):
    base = dict(exit_code=0, duration_s=1.0, summary_present=True)
    base.update(changes)
    return LegacyOutcome(**base)


SUMMARY_BLOCK = {"backend": "jax", "contour_method": "bezier", "Rt": 0.02, "epsilon": 10.0,
                 "gamma": 1.2, "run_defaults": {}, "reliability": {}, "configuration_id": None,
                 "spray_cstar_coupling": {"status": "disabled"}, "performance": {}, "material": "copper"}


def test_split_full_engine_success():
    summary = {**SUMMARY_BLOCK, "wall_sizing": {}, "cooling": {}, "structural": {},
               "injector": {"feasible": True}, "electric_pump": {"feasible": True},
               "pump_package": {"status": "complete"}, "injector_interface_resolution": {},
               "injector_package": {"status": "complete"}, "injector_interface": {},
               "wall_geometry": {}, "engine_assembly": {}}
    seen = ("S02.resolve", "S04.performance", "S05.contour", "S07.wall_sizing", "S07.cooling",
            "S07.structural", "S08.injector", "S09.pump", "S11.injector_package",
            "S12.injector_figures", "S10.interface", "S11.wall_cad", "S11.assembly", "S14.summary")
    stages = split_stages(summary, _outcome(stages_seen=seen, last_stage="S14.summary"))
    assert [s.id for s in stages] == list(LEGACY_RUNNER_STAGES)
    statuses = _statuses(stages)
    assert {k for k, v in statuses.items() if v == "skipped"} == {
        "S12.contour_figures", "S09.throttle_map", "S11.regen_cad"}
    assert statuses["S03.thermo"] == "succeeded"                     # implied
    assert all(s.source == "legacy_split" and s.error is None for s in stages)
    by_id = {s.id: s for s in stages}
    assert by_id["S03.thermo"].summary_keys == ("Rt", "gamma")
    assert by_id["S05.contour"].summary_keys == ("backend", "contour_method", "epsilon")
    assert by_id["S14.summary"].summary_keys == ("reliability", "configuration_id")
    assert by_id["S08.injector"].summary_keys == ("spray_cstar_coupling", "injector")


def test_split_nozzle_only_success_does_not_credit_the_spray_stub_to_s08():
    summary = {**SUMMARY_BLOCK, "wall_geometry": {}}
    seen = ("S02.resolve", "S04.performance", "S05.contour", "S12.contour_figures",
            "S11.wall_cad", "S14.summary")
    statuses = _statuses(split_stages(summary, _outcome(stages_seen=seen, last_stage="S14.summary")))
    assert statuses["S08.injector"] == "skipped"
    assert statuses["S14.summary"] == "succeeded"
    assert {s for s, v in statuses.items() if v == "succeeded"} == set(seen) | {"S03.thermo"}


def test_split_d02_contour_failure_without_summary():
    events = _events(("stage_started", "S02.resolve", 1), ("stage_finished", "S02.resolve", 5),
                     ("stage_started", "S04.performance", 5), ("stage_finished", "S04.performance", 6),
                     ("stage_started", "S05.contour", 6))
    outcome = _outcome(exit_code=None, summary_present=False,
                       exception="ValueError: eps 4.524 is outside the chart",
                       error="ValueError: eps 4.524 is outside the chart",
                       stages_seen=("S02.resolve", "S04.performance", "S05.contour"),
                       last_stage="S05.contour", failed_stage="S05.contour")
    stages = split_stages(None, outcome, events=events, ended_at="2026-12-12T15:30:09.000000Z")
    by_id = {s.id: s for s in stages}
    assert _statuses(stages)["S03.thermo"] == "succeeded"
    assert by_id["S03.thermo"].started_at is None                     # implied: no timestamps
    assert by_id["S05.contour"].status == "failed"
    assert by_id["S05.contour"].error == "ValueError: eps 4.524 is outside the chart"
    assert by_id["S05.contour"].started_at.endswith(":06.000000Z")
    assert by_id["S05.contour"].finished_at == "2026-12-12T15:30:09.000000Z"
    assert by_id["S04.performance"].finished_at.endswith(":06.000000Z")
    after = LEGACY_RUNNER_STAGES[legacy_index("S05.contour") + 1:]
    assert all(by_id[s].status == "blocked" and by_id[s].started_at is None for s in after)


def test_split_injector_gate_exit_after_the_pump_block():
    """With --electric-pump the injector gate is checked after S09: S08 fails, S09 succeeded."""

    summary = {**SUMMARY_BLOCK, "wall_sizing": {}, "cooling": {}, "structural": {},
               "injector": {"feasible": False}, "electric_pump": {"feasible": True},
               "injector_interface_resolution": {}}
    seen = ("S02.resolve", "S04.performance", "S05.contour", "S07.wall_sizing", "S07.cooling",
            "S07.structural", "S08.injector", "S09.pump")
    error = "injector gates FAILED — blocking chamber export; re-run with --allow-infeasible-injector"
    outcome = _outcome(exit_code=2, stages_seen=seen, last_stage="S09.pump",
                       hint_stage="S08.injector", failed_stage="S08.injector", error=error)
    statuses = _statuses(split_stages(summary, outcome))
    assert statuses["S08.injector"] == "failed"
    assert statuses["S09.pump"] == "succeeded"
    assert statuses["S10.interface"] == "blocked"     # its key's first writer is S09.pump
    assert statuses["S09.throttle_map"] == "blocked"


def test_split_marker_names_the_exit_stage_when_no_hint_matched():
    summary = {**SUMMARY_BLOCK, "electric_pump": {"feasible": True},
               "pump_package": {"status": "failed", "error": "KeyError: 'valid'"}}
    outcome = _outcome(exit_code=2, stages_seen=("S02.resolve", "S08.injector"),
                       last_stage="S08.injector", failed_stage="S08.injector",
                       error="requirement infeasible")
    stages = {s.id: s for s in split_stages(summary, outcome)}
    assert stages["S09.pump"].status == "failed" and stages["S09.pump"].error == "requirement infeasible"
    assert stages["S08.injector"].status == "succeeded"


@pytest.mark.skipif(not (REFERENCE / "summary.json").is_file(), reason="reference build archive absent")
def test_split_real_13kn_sl_full_pump_package_failure():
    summary = json.loads((REFERENCE / "summary.json").read_text(encoding="utf-8"))
    seen = ("S02.resolve", "S04.performance", "S05.contour", "S07.wall_sizing", "S07.cooling",
            "S07.structural", "S08.injector", "S09.pump")
    error = "requested pump CAD package failed a required geometry/export gate: KeyError: 'valid'"
    outcome = _outcome(exit_code=2, stages_seen=seen, last_stage="S09.pump",
                       hint_stage="S09.pump", failed_stage="S09.pump", error=error)
    stages = {s.id: s for s in split_stages(summary, outcome)}
    assert stages["S09.pump"].status == "failed" and stages["S09.pump"].error == error
    assert stages["S09.pump"].summary_keys == ("electric_pump", "pump_package")
    assert all(stages[s].status == "succeeded" for s in seen if s != "S09.pump")
    assert stages["S12.contour_figures"].status == "skipped"
    assert stages["S11.wall_cad"].status == "blocked"


def test_split_user_cancel_marks_the_in_flight_stage_cancelled():
    seen = ("S02.resolve", "S04.performance", "S05.contour", "S07.wall_sizing", "S07.cooling")
    outcome = _outcome(exit_code=None, cancelled=True, cancel_trigger="cancel_file",
                       stages_seen=seen, last_stage="S07.cooling", failed_stage="S07.cooling")
    stages = {s.id: s for s in split_stages(None, outcome, cancel=CancelRequest(TS))}
    assert stages["S07.cooling"].status == "cancelled" and stages["S07.cooling"].error is None
    assert stages["S12.contour_figures"].status == "skipped"
    assert stages["S03.thermo"].status == "succeeded"
    assert all(stages[s].status == "blocked"
               for s in LEGACY_RUNNER_STAGES[legacy_index("S07.cooling") + 1:])


def test_split_memory_cancel_on_a_synthesised_outcome_fails_with_the_detail():
    detail = "memory limit 6 GB exceeded (footprint 6.4 GB) in S11.regen_cad"
    request = CancelRequest(TS, True, "memory", detail, "supervisor")
    events = _events(("stage_started", "S02.resolve", 1), ("stage_started", "S11.regen_cad", 3))
    outcome = synthesise_outcome(events, returncode=-9, duration_s=4.0, summary_present=False,
                                 cancel=request)
    assert outcome.error == detail and outcome.failed_stage == "S11.regen_cad"
    stages = {s.id: s for s in split_stages(None, outcome, events=events, cancel=request)}
    assert stages["S11.regen_cad"].status == "failed" and stages["S11.regen_cad"].error == detail
    assert stages["S11.wall_cad"].status == "succeeded"      # always-run, before the in-flight stage
    assert stages["S14.summary"].status == "blocked"


def test_split_unrequested_sigterm_fails_the_in_flight_stage():
    outcome = _outcome(exit_code=None, cancelled=True, cancel_trigger="sigterm",
                       stages_seen=("S02.resolve", "S05.contour"), last_stage="S05.contour")
    stages = {s.id: s for s in split_stages(None, outcome)}
    assert stages["S05.contour"].status == "failed"
    assert stages["S05.contour"].error == unrequested_cancel_error("sigterm")
    assert "no cancel was requested" in unrequested_cancel_error("sigterm")


def test_split_success_wins_over_a_cancel_request():
    summary = {**SUMMARY_BLOCK, "wall_geometry": {}}
    outcome = _outcome(stages_seen=("S02.resolve", "S05.contour", "S14.summary"), last_stage="S14.summary")
    statuses = _statuses(split_stages(summary, outcome, cancel=CancelRequest(TS)))
    assert "cancelled" not in statuses.values() and statuses["S14.summary"] == "succeeded"


def test_split_without_any_banner_falls_back_to_the_initial_stage():
    outcome = _outcome(exit_code=1, error="runner exited with status 1")
    stages = {s.id: s for s in split_stages(None, outcome)}
    assert stages[INITIAL_STAGE].status == "failed"
    assert all(s.status == "blocked" for k, s in stages.items() if k != INITIAL_STAGE)


# --------------------------------------------------------------------------- #
# synthesise_outcome / stage_corrections                                        #
# --------------------------------------------------------------------------- #

def test_synthesise_outcome_messages():
    events = _events(("stage_started", "S02.resolve", 1), ("stage_started", "S05.contour", 2),
                     ("log", None, 3, {"stream": "stdout",
                                       "line": "    chamber geometry rejected: too short"}))
    killed = synthesise_outcome(events, returncode=-9, duration_s=1.0, summary_present=False)
    assert killed.exception == "job host killed by signal 9 (SIGKILL)"
    assert killed.error == "job host killed by SIGKILL (likely out of memory) in S05.contour"
    assert killed.stages_seen == ("S02.resolve", "S05.contour")
    assert killed.hint_stage == "S05.contour" and killed.exit_code is None and not killed.cancelled
    crashed = synthesise_outcome(events[:1], returncode=1, duration_s=1.0, summary_present=True)
    assert crashed.error == "job host exited with status 1 without an outcome in S02.resolve"
    never = synthesise_outcome([], returncode=None, duration_s=0.0, summary_present=False,
                               start_error="could not start the job host: [Errno 2] no python")
    assert never.error == "could not start the job host: [Errno 2] no python before the first stage"
    assert never.last_stage is None


def test_stage_corrections_cover_changed_and_unreported_stages():
    events = _events(("stage_started", "S02.resolve", 1), ("stage_finished", "S02.resolve", 2),
                     ("stage_started", "S05.contour", 2), ("stage_finished", "S05.contour", 3))
    stages = (StageRecord("S02.resolve", "succeeded", source="legacy_split"),
              StageRecord("S05.contour", "failed", error="D-02", source="legacy_split"),
              StageRecord("S14.summary", "blocked", source="legacy_split"))
    assert stage_corrections(stages, events) == [
        ("S05.contour", {"status": "failed", "source": "legacy_split", "corrective": True, "error": "D-02"}),
        ("S14.summary", {"status": "blocked", "source": "legacy_split", "corrective": True}),
    ]


# --------------------------------------------------------------------------- #
# run_legacy with the real bridge, sink and token (child interpreter, no JAX)   #
# --------------------------------------------------------------------------- #

REAL_COLLABORATORS = r"""
import json, os, signal, sys, time
from pathlib import Path
from lrekit.service import events, legacy
from lrekit.service.cancel import CancelToken
from lrekit.service.record import JobDocument
from lrekit.service.store import RunPaths

store, run_id, scenario = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
paths = RunPaths(store, run_id).create()
token = CancelToken(paths.root)

def main(argv):
    print("▸ Performance  (frozen)")
    if scenario == "boundary":
        token.request(reason="user")          # what api.cancel writes
        print("▸ Constructing contour")       # the bridge checks the token here
        time.sleep(10)
        return 0
    if scenario == "sigterm":
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(10)
        return 0
    os.write(1, b"native line on fd 1\n")
    (Path(argv[-1]) / "summary.json").write_text("{}", encoding="utf-8")
    print("▸ Done")
    return 0

job = JobDocument("engine", workflow="design_package", legacy_argv=("--no-banner",))
sink = events.EventSink(paths.events, paths.run_id)
outcome = legacy.run_legacy(job, paths, sink=sink, cancel=token, runner_main=main)
sink.close()
print("OUTCOME " + json.dumps(outcome.to_dict()))
"""


def _run_real(tmp_path, scenario):
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(SRC), "NO_COLOR": "1"}
    result = subprocess.run([sys.executable, "-s", "-c", REAL_COLLABORATORS, str(tmp_path), RUN_ID, scenario],
                            capture_output=True, text=True, timeout=60, env=env, cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(l for l in result.stdout.splitlines() if l.startswith("OUTCOME "))
    paths = RunPaths(tmp_path, RUN_ID)
    events = list(events_module.read_events(paths.events))
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    return LegacyOutcome.from_dict(json.loads(line[len("OUTCOME "):])), events, paths


def test_run_legacy_with_the_real_bridge_success_and_native_output(tmp_path):
    outcome, events, paths = _run_real(tmp_path, "success")
    assert outcome.succeeded and outcome.summary_present
    assert outcome.stages_seen == ("S02.resolve", "S04.performance", "S14.summary")
    started = [e.stage for e in events if e.type == "stage_started"]
    assert started == ["S02.resolve", "S04.performance", "S14.summary"]
    log = paths.log.read_text(encoding="utf-8")
    assert "▸ Performance  (frozen)" in log and "native line on fd 1" in log
    assert not any(e.type == "cancel_requested" for e in events)


def test_run_legacy_with_the_real_token_stops_at_the_next_banner(tmp_path):
    started = time.monotonic()
    outcome, events, paths = _run_real(tmp_path, "boundary")
    assert time.monotonic() - started < 9                    # did not sleep through
    assert outcome.cancelled and outcome.cancel_trigger == "cancel_file"
    assert outcome.last_stage == "S05.contour" and outcome.exit_code is None
    requested = [e for e in events if e.type == "cancel_requested"]
    assert len(requested) == 1
    assert requested[0].payload["trigger"] == "cancel_file"
    assert requested[0].payload["reason"] == "user" and requested[0].payload["hard"] is False


def test_run_legacy_with_the_real_token_turns_sigterm_into_a_cancel(tmp_path):
    started = time.monotonic()
    outcome, events, paths = _run_real(tmp_path, "sigterm")
    assert time.monotonic() - started < 9
    assert outcome.cancelled and outcome.cancel_trigger == "sigterm"
    assert outcome.last_stage == "S04.performance"
    requested = [e for e in events if e.type == "cancel_requested"]
    assert len(requested) == 1 and requested[0].payload["trigger"] == "sigterm"
