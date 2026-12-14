"""Parity suite (JOB_SERVICE_PLAN §3): the job service against the legacy-runner goldens.

Every test here carries the ``parity`` marker and skips when its golden is
absent (``conftest.require_golden``).  Three layers:

* golden integrity (fast): each golden is complete, self-consistent and
  still matches the bytes it recorded; M0 acceptance is "goldens for all 4
  argfiles, including failure goldens" (plan §8);
* golden self-parity (fast): ``compare(golden, golden)`` passes on real data;
* runs (``slow`` too; each runs an argfile, so run them under the heavy-run
  watchdog): a fresh legacy run matches its golden (the baseline is
  deterministic, which is what lets the summary rule be ``rel 1e-9``).  The
  job-service runs (M1 acceptance "all 4 argfiles run via submit", plus the
  cancel timing) live in ``test_e2e_submit.py``, driven by
  ``tests/service/e2e_submit.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.service.parity.compare import (
    CASES_BY_NAME,
    GOLDEN_FILENAME,
    GOLDEN_SCHEMA,
    PARITY_CASES,
    REPO_ROOT,
    compare,
    list_files,
    sha256_file,
)

pytestmark = pytest.mark.parity

CASE_IDS = [case.name for case in PARITY_CASES]


def _golden(path: Path) -> dict:
    return json.loads((path / GOLDEN_FILENAME).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Golden integrity                                                              #
# --------------------------------------------------------------------------- #


def test_m0_goldens_cover_all_four_argfiles(golden_states):
    """Plan §8 M0: goldens for all four argfiles, including the failure goldens."""

    states = {name: state for name, (_path, state) in golden_states.items()}
    if not any(state == "complete" for state in states.values()):
        pytest.skip("no goldens generated on this machine")
    assert states == {name: "complete" for name in CASE_IDS}, states
    kinds = {name: _golden(path)["outcome"]["kind"] for name, (path, _state) in golden_states.items()}
    assert sorted(kind for kind in kinds.values()) == ["failure", "failure", "success", "success"], kinds


@pytest.mark.parametrize("name", CASE_IDS)
def test_golden_is_complete_and_matches_its_bytes(name, golden_for):
    path = golden_for(name)
    doc = _golden(path)
    case = CASES_BY_NAME[name]
    assert doc["schema"] == GOLDEN_SCHEMA
    assert doc["case"]["name"] == name and doc["case"]["argfile"] == case.argfile
    assert doc["git"]["src_changes_outside_service"] == [], "golden taken on a modified runner"
    assert doc["case"]["argfile_sha256"] == sha256_file(REPO_ROOT / case.argfile), \
        "the argfile changed since the golden was taken: regenerate it"
    assert doc["run"]["exit_code"] >= 0
    assert (path / "log.txt").is_file() and (path / "streams.jsonl").is_file()

    recorded = {entry["path"]: entry for entry in doc["inventory"]}
    on_disk = list_files(path / "out") if (path / "out").is_dir() else []
    assert sorted(recorded) == on_disk
    for rel, entry in recorded.items():
        assert sha256_file(path / "out" / rel) == entry["sha256"], f"{rel} changed since the golden was taken"
        if entry["format"] == "step":
            assert entry["step"].get("valid") is not None, f"{rel} was never measured: {entry['step']}"
        if entry["format"] == "png":
            assert entry["png"].get("width"), f"{rel}: {entry['png']}"

    outcome = doc["outcome"]
    if outcome["kind"] == "failure":
        assert outcome["failed_stage"] and outcome["message"], outcome
        assert doc["run"]["exit_code"] != 0 or outcome["exception"]
    else:
        assert doc["run"]["exit_code"] == 0 and doc["summary_present"]
        assert outcome["failed_stage"] is None


@pytest.mark.parametrize("name", CASE_IDS)
def test_golden_self_parity(name, golden_for):
    path = golden_for(name)
    report = compare(path, path)
    assert report.ok, report.format()
    assert report.checked.get("outcome") == 1


# --------------------------------------------------------------------------- #
# Runs (slow)                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@pytest.mark.parametrize("name", CASE_IDS)
def test_fresh_legacy_run_matches_golden(name, golden_for, tmp_path):
    """The baseline is reproducible: a repeat legacy run passes parity with its golden."""

    from tests.service.parity import make_goldens

    golden = golden_for(name)
    doc = _golden(golden)
    changed = make_goldens.baseline_state(doc["baseline_sha"])["src_changes_outside_service"]
    if changed:
        pytest.skip(f"src/ differs from {doc['baseline_sha']} outside the service: {changed[:3]}")
    make_goldens.run_case(CASES_BY_NAME[name], tmp_path / name, sha=doc["baseline_sha"])
    report = compare(golden, tmp_path / name)
    assert report.ok, report.format()


def test_goldens_root_override_is_honoured(monkeypatch, tmp_path):
    """``$LREKIT_PARITY_GOLDENS`` moves the goldens root (no golden needed)."""

    from tests.service.parity.compare import golden_dir

    monkeypatch.setenv("LREKIT_PARITY_GOLDENS", str(tmp_path))
    assert golden_dir("x", sha="abc") == tmp_path / "abc" / "x"
    monkeypatch.delenv("LREKIT_PARITY_GOLDENS")
    assert golden_dir("x", sha="abc") == Path(os.fspath(REPO_ROOT / "builds" / "_goldens" / "abc" / "x"))
