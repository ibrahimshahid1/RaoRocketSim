"""Synthetic checks for reported evidence. No evaluator runs are needed."""

import json
from types import SimpleNamespace

import pytest

from lrekit.optimization.execute import _model_consistency
from lrekit.optimization.snapshot import (
    SNAPSHOT_FIELD_MANIFEST,
    EngineAnalysisSnapshot,
    SnapshotSection,
    _legacy_thermochemistry_identity,
    _traditional_thermochemistry_identity,
    available,
    compare_snapshots,
    unavailable,
)


def _snapshot(source, identity):
    sections = {
        name: SnapshotSection({key: unavailable("fixture") for key in keys})
        for name, keys in SNAPSHOT_FIELD_MANIFEST.items()
    }
    sections["provenance"].fields["thermochemistry"] = available(identity)
    sections["constraints_gates"].fields["numerical_validity"] = available(True)
    return EngineAnalysisSnapshot(source=source, warnings=(), **sections)


def _compare(left, right):
    return compare_snapshots(
        _snapshot("mdo", left), _snapshot("traditional", right)
    ).scalars


TABLE = "a" * 64
WORDS = [0, 1, 2, 3, 4, 5, 6, 0xFFFFFFFF]
FINGERPRINT = "".join(f"{word:08x}" for word in WORDS)
TABLE_PATH = "provenance.thermochemistry.table_sha256"
SURFACE_PATH = "provenance.thermochemistry.surface_fingerprint"
COOLANT_FILE_PATH = "provenance.thermochemistry.coolant_table_file_sha256"


def test_pinned_identity_survives_snapshot_and_compares_by_full_digest():
    state = {"table_sha256": TABLE.upper(), "surface_fingerprint": FINGERPRINT}
    thermo = SimpleNamespace(mode="fixture", source="pin", chamber_state=state)
    identity = _traditional_thermochemistry_identity(thermo)
    assert identity["table_sha256"] == TABLE.upper()
    assert identity["surface_fingerprint"] == FINGERPRINT
    left = _snapshot("mdo", {"table_sha256": TABLE, "surface_fingerprint": WORDS})
    right = _snapshot("traditional", identity)
    report = json.loads(json.dumps(compare_snapshots(left, right).to_dict(), allow_nan=False))
    rows = report["scalars"]
    assert rows[TABLE_PATH]["status"] == "within_tolerance"
    assert rows[SURFACE_PATH]["status"] == "within_tolerance"
    assert rows[SURFACE_PATH]["left"] == FINGERPRINT


@pytest.mark.parametrize("field,path", [
    ("table_sha256", TABLE_PATH), ("surface_fingerprint", SURFACE_PATH),
])
def test_equal_outputs_do_not_hide_distinct_sources(field, path):
    left = {"table_sha256": TABLE, "surface_fingerprint": WORDS}
    right = {"table_sha256": TABLE, "surface_fingerprint": FINGERPRINT}
    right[field] = right[field][:-1] + "b"
    rows = _compare(left, right)
    assert rows["constraints_gates.numerical_validity"].status == "within_tolerance"
    assert rows[path].status == "different"


@pytest.mark.parametrize("right_digest, status", [
    (TABLE.upper(), "within_tolerance"),
    ("b" * 64, "different"),
    (TABLE[:12], "not_comparable"),
    (None, "not_comparable"),
])
def test_coolant_comparison_requires_the_full_recorded_archive_digest(right_digest, status):
    left = {"coolant_table_file_sha256": TABLE}
    right = {"coolant_table_file_sha256": right_digest}
    rows = _compare(left, right)
    assert rows[COOLANT_FILE_PATH].status == status


@pytest.mark.parametrize("bad", [
    None, "", "a" * 12, "g" * 64, WORDS[:-1], [True] * 8,
    [-1] * 8, [2**32] * 8, [0.0] * 8,
])
def test_missing_or_malformed_identity_is_never_a_match(bad):
    identity = {"table_sha256": bad, "surface_fingerprint": bad}
    rows = _compare(identity, identity)
    for path in (TABLE_PATH, SURFACE_PATH):
        assert rows[path].not_comparable
        assert rows[path].not_comparable_reason


def test_legacy_mission_reconstruction_is_not_a_recorded_source():
    mission = SimpleNamespace(uses_chamber_table=True)
    legacy = _legacy_thermochemistry_identity(mission, SimpleNamespace(content_sha256=TABLE))
    assert legacy["reconstructed_from_mission"]["table_sha256"] == TABLE
    assert _compare(legacy, {"table_sha256": TABLE})[TABLE_PATH].not_comparable


def test_diagnostic_summary_distinguishes_mismatch_from_missing_evidence():
    left = _snapshot("mdo", {"table_sha256": TABLE, "surface_fingerprint": WORDS})
    right = _snapshot("traditional", {"table_sha256": "b" * 64})
    summary = _model_consistency(compare_snapshots(left, right))
    assert summary["acceptance_policy"] == "diagnostic_only"
    assert summary["status"] == "unknown"
    assert TABLE_PATH in summary["different_fields"]
    assert SURFACE_PATH in summary["not_comparable_fields"]
