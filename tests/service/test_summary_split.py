"""What a legacy ``summary.json`` proves (IBR-50, plan §1.3, §3 Step 1, §6).

Pins the evidence and failure predicates that ``legacy.split_stages`` and the
backfill's ``run_status`` are built on: a key proves its *first writer* ran
(not its owner), gate exits are failures even without a ``status`` marker,
and ``wall_geometry`` is the end-of-run marker.  The runner is read as text;
real builds are read only when the archive is present.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import lrekit
from lrekit.service.manifest import (
    LEGACY_SUMMARY_KEY_ORDER,
    SUMMARY_KEY_FIRST_WRITER,
    SUMMARY_KEY_OWNERS,
    summary_evidence,
    summary_failures,
    summary_fragments,
    summary_run_status,
)
from lrekit.service.stage_ids import (
    LEGACY_ALWAYS_RUN,
    LEGACY_RUNNER_STAGES,
    legacy_index,
)

SRC = Path(lrekit.__file__).resolve().parent.parent
RUNNER_TEXT = (SRC / "lrekit" / "application" / "runner.py").read_text(encoding="utf-8")

#: Keys the runner writes in its summary block (dict born at 4923, assignments
#: up to ``material`` at 5059), all inside S05.contour's line range.
SUMMARY_BLOCK_KEYS = LEGACY_SUMMARY_KEY_ORDER[:LEGACY_SUMMARY_KEY_ORDER.index("material") + 1]


def _summary_block(**extra) -> dict:
    """The keys every summary that exists at all carries, plus *extra*."""

    summary = {key: {} for key in SUMMARY_BLOCK_KEYS}
    summary["spray_cstar_coupling"] = {"enabled": False, "status": "disabled"}
    summary.update(extra)
    return summary


# --------------------------------------------------------------------------- #
# evidence: a key proves its first writer ran                                   #
# --------------------------------------------------------------------------- #

def test_spray_coupling_stub_does_not_prove_the_injector_ran():
    """Nozzle-only runs (13kn_rao_bvp_flowfield) carry the 'disabled' stub but never ran S08."""

    evidence = summary_evidence(_summary_block(wall_geometry={}))
    assert "S08.injector" not in evidence
    assert "spray_cstar_coupling" in evidence["S05.contour"]
    assert set(evidence) == {"S05.contour", "S11.wall_cad"}
    # ownership (which fragment a key belongs to, for parity) is unchanged
    fragments, _ = summary_fragments(_summary_block())
    assert "spray_cstar_coupling" in fragments["S08.injector"]


def test_summary_block_keys_prove_the_contour_stage_not_their_owners():
    evidence = summary_evidence(_summary_block())
    assert set(evidence) == {"S05.contour"}
    for key in ("configuration_id", "model_provenance", "performance", "material", "gamma"):
        assert SUMMARY_KEY_FIRST_WRITER[key] == "S05.contour", key
        assert SUMMARY_KEY_OWNERS[key] != "S05.contour", key


def test_interface_resolution_proves_the_pump_block():
    """``injector_interface_resolution`` is written at 6444, inside S09.pump."""

    assert summary_evidence({"injector_interface_resolution": {}}) == {
        "S09.pump": ("injector_interface_resolution",)}
    assert summary_evidence(None) == {} and summary_evidence({"best": 1}) == {}


def test_summary_block_keys_are_written_before_any_post_contour_stage():
    """Static: the first-writer table matches where the runner writes those keys."""

    born = RUNNER_TEXT.index("    summary = {\n")
    block_end = RUNNER_TEXT.index("\n    }\n", born)
    later_banners = [RUNNER_TEXT.index(f'bold("{title}")') for title in
                     ("MOC construction", "Sizing wall + channels", "Cooling analysis", "Injector")]
    for key in SUMMARY_BLOCK_KEYS:
        literal = re.search(rf'"{key}"\s*:', RUNNER_TEXT[born:block_end])
        if literal is not None:
            position = born + literal.start()
        else:
            position = re.search(rf'summary\[\s*"{key}"\s*\]\s*=', RUNNER_TEXT).start()
        assert born <= position < min(later_banners), key


def test_always_run_stages_are_runner_stages_in_order():
    assert set(LEGACY_ALWAYS_RUN) <= set(LEGACY_RUNNER_STAGES)
    assert list(LEGACY_ALWAYS_RUN) == sorted(LEGACY_ALWAYS_RUN, key=legacy_index)
    assert {"S02.resolve", "S03.thermo", "S04.performance", "S05.contour"} <= set(LEGACY_ALWAYS_RUN)


# --------------------------------------------------------------------------- #
# failures: gate exits are failures even without a status marker                #
# --------------------------------------------------------------------------- #

def _stages(summary) -> list[str]:
    return [failure.stage for failure in summary_failures(summary)]


def test_injector_and_pump_gate_exits_are_failures():
    injector_exit = _summary_block(injector={"feasible": False}, electric_pump={"feasible": True})
    assert _stages(injector_exit) == ["S08.injector"]
    assert "injector gates FAILED" in summary_failures(injector_exit)[0].error
    pump_exit = _summary_block(injector={"feasible": True}, electric_pump={"feasible": False},
                               pump_package={})
    assert _stages(pump_exit) == ["S09.pump"]
    both = _summary_block(injector={"feasible": False}, electric_pump={"feasible": False})
    assert _stages(both) == ["S08.injector", "S09.pump"]          # nozzle_run
    for summary in (injector_exit, pump_exit, both):
        assert summary_run_status(summary) == "failed"


def test_allowed_infeasibility_that_reaches_wall_cad_is_not_a_failure():
    """--allow-infeasible-injector/-pump: the run continues and writes wall_geometry."""

    summary = _summary_block(injector={"feasible": False}, electric_pump={"feasible": False},
                             wall_geometry={})
    assert summary_failures(summary) == ()
    assert summary_run_status(summary) == "succeeded"


def test_status_markers_are_failures_wherever_they_occur():
    rejected = _summary_block(injector={"rejected": "InjectorUnsupportedState: x"}, wall_geometry={})
    assert [(f.stage, f.error) for f in summary_failures(rejected)] == [
        ("S08.injector", "injector rejected: InjectorUnsupportedState: x")]
    package = _summary_block(pump_package={"status": "failed", "error": "KeyError: 'valid'"})
    assert [(f.stage, f.key, f.error) for f in summary_failures(package)] == [
        ("S09.pump", "pump_package", "pump CAD package failed: KeyError: 'valid'")]
    late = _summary_block(injector_throttle_map={"status": "failed"},
                          injector_package={"status": "failed", "error": "gate"})
    assert _stages(late) == ["S09.throttle_map", "S11.injector_package"]
    assert summary_failures(late)[0].error == "throttle map failed: no error recorded"


def test_run_status_is_unknown_when_the_summary_proves_nothing():
    assert summary_run_status(None) == "unknown"                    # no summary.json
    assert summary_run_status({}) == "unknown"
    assert summary_run_status(_summary_block()) == "unknown"        # older schema, no marker
    assert summary_run_status({"best": {}, "config": {}}) == "unknown"  # research script
    assert summary_run_status(_summary_block(injector="infeasible")) == "unknown"  # not a mapping
    assert summary_run_status(_summary_block(wall_geometry={})) == "succeeded"


def test_wall_geometry_is_the_end_of_run_marker():
    """Static: every summary.json write before wall_geometry is an early exit; after it, only
    the final write precedes ``return 0`` (so wall_geometry present means every gate passed)."""

    marker = re.search(r'^    summary\["wall_geometry"\] = ', RUNNER_TEXT, re.M)
    assert marker is not None, "wall_geometry must be assigned at function level, outside any if"
    writes = [m.start() for m in re.finditer(r'\(args\.out / "summary\.json"\)\.write_text', RUNNER_TEXT)]
    assert len(writes) >= 2
    final = writes[-1]
    assert all(w < marker.start() for w in writes[:-1])
    assert final > marker.start()
    tail = RUNNER_TEXT[final:RUNNER_TEXT.index('\nif __name__ == "__main__":')]
    assert "return 0" in tail and "return 2" not in tail and "raise " not in tail
    for early in writes[:-1]:
        window = RUNNER_TEXT[early:early + 400]
        assert "return 2" in window, RUNNER_TEXT[early:early + 120]


# --------------------------------------------------------------------------- #
# real builds (read-only; skipped when the archive is absent)                   #
# --------------------------------------------------------------------------- #

def _archive() -> Path | None:
    for parent in (SRC, *SRC.parents):
        candidate = parent / "builds" / "_archive_2026-11-05"
        if candidate.is_dir():
            return candidate
    return None


@pytest.mark.parametrize("build, status, failed, s08_evidence", [
    ("tests/13kn_sl_full", "failed", ["S09.pump"], True),           # pump_package KeyError
    ("nozzle_run", "failed", ["S08.injector", "S09.pump"], True),     # both gate exits
    ("tests/13kn_rao_bvp_flowfield", "succeeded", [], False),         # nozzle-only, stub
    ("tests/13kn_sl_fast", "succeeded", [], True),
    ("run_smoke", "unknown", [], False),                              # 2026-07 schema
])
def test_predicates_on_real_builds(build, status, failed, s08_evidence):
    archive = _archive()
    path = None if archive is None else archive / build / "summary.json"
    if path is None or not path.is_file():
        pytest.skip(f"builds/_archive_2026-11-05/{build} not present")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary_run_status(summary) == status
    assert _stages(summary) == failed
    assert ("S08.injector" in summary_evidence(summary)) is s08_evidence
