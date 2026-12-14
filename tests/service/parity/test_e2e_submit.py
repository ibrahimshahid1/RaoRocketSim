"""M1 acceptance through the job service (JOB_SERVICE_PLAN §8 M1), driven by ``tests/service/e2e_submit.py``.

* ``test_service_run_matches_golden`` -- each of the four reference argfiles
  runs via ``api.submit`` on LocalBackend, reaches the golden's terminal
  state, writes ordered events and typed, hashed artifacts, and passes
  parity with its 391385c golden (the two eps-4.524 argfiles are
  failure-parity).
* ``test_soft_cancel_at_a_boundary_is_under_5_s`` -- the full-engine run is
  cancelled when its second ``stage_started`` event appears and must end
  ``cancelled`` within 5 s of that event.

Every test runs the real runner in a worker subprocess: ``parity`` and
``slow``, skipped without goldens.  Run them under the heavy-run watchdog
(the worker is tied to the pytest process, so the watchdog's ppid-tree
accounting covers it and the worker cancels itself if pytest dies)::

    heavy_run.py --mem-gb 5 -- python -m pytest -m parity tests/service/parity/test_e2e_submit.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.service import e2e_submit
from tests.service.parity.compare import PARITY_CASES

pytestmark = [pytest.mark.parity, pytest.mark.slow]

CASE_IDS = [case.name for case in PARITY_CASES]


@pytest.fixture
def e2e_store(tmp_path):
    """A fresh app store; every run still active at teardown is hard-cancelled."""

    store = tmp_path / "store"
    store.mkdir()
    yield store
    from lrekit.service import api

    runs = store / "runs"
    for run_dir in sorted(runs.iterdir()) if runs.is_dir() else ():
        try:
            if api.status(run_dir.name, store=store).run_status in ("queued", "running"):
                api.cancel(run_dir.name, hard=True, store=store)
                api.wait(run_dir.name, timeout_s=60, store=store)
        except Exception:  # noqa: BLE001 - teardown must try every run
            pass


@pytest.mark.parametrize("name", CASE_IDS)
def test_service_run_matches_golden(name, golden_for, e2e_store):
    golden = golden_for(name)
    result = e2e_submit.run_case(name, store=e2e_store, golden=golden)
    assert not result.problems, result.problems
    assert result.parity_ok, result.parity.get("differences")
    expected = {"success": "succeeded", "failure": "failed"}[result.expected_kind]
    assert result.run_status == expected
    events = result.events
    assert events["stage_started"] and events["stage_started"][0] == "S02.resolve"
    assert events["by_type"].get("run_finished") == 1
    artifacts = result.artifacts
    assert artifacts["count"] == artifacts["files_in_out"] == artifacts["sha256_verified"]
    assert artifacts["other_role"] == 0
    if expected == "succeeded":
        assert artifacts["count"] > 0
        assert Path(result.run_dir, "out", "summary.json").is_file()


def test_soft_cancel_at_a_boundary_is_under_5_s(golden_for, e2e_store):
    golden_for(e2e_submit.CANCEL_CASE)  # skip on machines without goldens
    result = e2e_submit.run_cancel(store=e2e_store)
    assert result.run_status == "cancelled", result.to_dict()
    assert not result.problems, result.problems
    assert result.ended_minus_boundary_s is not None
    assert result.ended_minus_boundary_s < e2e_submit.CANCEL_TARGET_S, result.to_dict()
    assert result.events["by_type"].get("cancelled") == 1
    assert result.events["by_type"].get("cancel_requested") == 1
