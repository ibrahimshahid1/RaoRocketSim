"""v2 chamber tables: packaged-table identity and accuracy, and (when NASA CEA
is installed) regeneration of seeded cells (IBR-54, G2).

The packaged-table tests need no ``cea``: they verify the catalog hashes, the
embedded provenance/gate metadata, the frozen-gamma definition, and re-check
the runtime TensorSpline2D against the CEA hold-out values stored in each
table (independent CEA points, not grid nodes).  The regeneration test skips
cleanly without ``cea``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from lrekit.optimization.properties import (  # noqa: E402
    CEA_CATALOG_MANIFEST_RESOURCE,
    load_cea_catalog_manifest,
    load_chamber_surfaces,
    _catalog_resource,
)
from lrekit.thermochemistry import chamber_table as ct  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PAIRS = ("LOX/RP-1", "LOX/LCH4", "LOX/LH2", "N2O4/MMH")


def _entry(propellant):
    manifest = load_cea_catalog_manifest()
    return next(e for e in manifest["tables"] if e["propellant"] == propellant)


def _payload(entry):
    return _catalog_resource(f"data/cea_tables/{entry['resource']}").read_bytes()


@pytest.mark.parametrize("propellant", PAIRS)
def test_packaged_table_hash_metadata_and_gamma_definition(propellant):
    entry = _entry(propellant)
    payload = _payload(entry)
    assert hashlib.sha256(payload).hexdigest() == entry["table"]["file_sha256"]
    data = ct.read_chamber_table(BytesIO(payload), label=entry["resource"])
    assert data.content_sha256 == entry["table"]["content_sha256"]
    meta = data.metadata
    sidecar = json.loads(_catalog_resource(
        f"data/cea_tables/{entry['metadata_resource']}").read_text(encoding="utf-8"))
    assert sidecar["resource"] == entry["resource"]
    assert sidecar["metadata"] == meta
    assert sidecar["content_sha256"] == data.content_sha256
    assert sidecar["file_sha256"] == entry["table"]["file_sha256"]
    assert meta["gamma_definition"] == "frozen_chamber_cp_over_cv"
    assert meta["thermochemistry_mode"] == "frozen_chamber"
    assert meta["source_class"] == "generated"
    assert meta["tool"]["python_package"] == "cea"
    assert meta["tool"]["version"] == "3.3.4"
    for key in ("thermo_lib_sha256", "trans_lib_sha256", "R_internal_J_kmol_K"):
        assert key in meta["tool"]
    assert {r["role"] for r in meta["reactants"]} == {"oxidizer", "fuel"}
    assert all("source" in r and r["T_K"] > 0 for r in meta["reactants"])
    for key in ("solve_a", "solve_b", "never", "strict"):
        assert key in meta["recipe"]
    assert meta["gates"]["thresholds"]["holdout_max_relative_error"] == 1.0e-4
    assert meta["gates"]["grid_attempts"][-1]["passed"] is True
    assert meta["generator"]["script"] == "scripts/generate_chamber_tables.py"
    assert len(meta["generator"]["script_sha256"]) == 64
    # gamma_fr is cp/cv of the frozen chamber gas: cp/(cp - Ru/MW) identity
    # holds to CEA's internal-R precision (8314.51 vs CODATA, 6e-6).
    arrays = data.arrays
    R = ct.gas_constant(arrays["MW"])
    implied = arrays["cp_fr"] / (arrays["cp_fr"] - R)
    np.testing.assert_allclose(arrays["gamma_fr"], implied, rtol=2.0e-5)
    # frozen gamma exceeds the equilibrium gamma_s everywhere in the box
    assert np.all(arrays["gamma_fr"] > arrays["gamma_s_eq"])


@pytest.mark.parametrize("propellant", PAIRS)
def test_runtime_spline_reproduces_stored_cea_holdout_values(propellant):
    surfaces = load_chamber_surfaces("catalog", expected_propellant=propellant)
    data = ct.read_chamber_table(BytesIO(_payload(_entry(propellant))), label=propellant)
    pc = data.arrays["holdout_Pc"]
    of = data.arrays["holdout_OF"]
    ref = data.arrays["holdout_values"]
    assert pc.size >= 400
    got = surfaces.table.evaluate_host(pc, of)
    rel = np.abs(got - ref) / np.abs(ref)
    assert float(rel.max()) <= 1.0e-4, dict(zip(ct.CHAMBER_FIELDS, rel.max(axis=0)))
    # The generator used SciPy. The NumPy host implementation should reproduce
    # the recorded per-field maxima within floating-point roundoff.
    recorded = data.metadata["gates"]["holdout"]["per_field"]
    np.testing.assert_allclose(rel.max(axis=0),
                               [recorded[f]["max_relative_error"] for f in ct.CHAMBER_FIELDS],
                               rtol=0, atol=1.e-12)


def test_lox_rp1_check_value_at_13kn_design_point():
    """Plan check value: (2.176 MPa, O/F 2.27): Tc 3421.5 +/- 0.3 K and
    gamma_fr 1.2222 +/- 2e-4 (CEA 3.3.4, frozen chamber)."""

    s = load_chamber_surfaces("catalog", expected_propellant="LOX/RP-1")
    state = s.evaluate_host(2.176e6, 2.27)
    assert abs(state["Tc"] - 3421.5) <= 0.3
    assert abs(state["gamma"] - 1.2222) <= 2.0e-4
    assert s.label.startswith("cea_frozen_chamber_v2:")


def test_lox_rp1_table_records_the_sp125_crosscheck():
    data = ct.read_chamber_table(BytesIO(_payload(_entry("LOX/RP-1"))), label="rp1")
    check = data.metadata["gates"]["sp125_crosscheck"]
    assert check["passed"] is True
    assert check["source"].startswith("NASA SP-125 PDF p. 94")


def test_catalog_manifest_is_v2_and_blocks_n2o_ethanol():
    manifest = load_cea_catalog_manifest()
    assert CEA_CATALOG_MANIFEST_RESOURCE.endswith("catalog_v2.json")
    assert manifest["manifest_schema_version"] == 2
    assert manifest["table_format"] == ct.CHAMBER_TABLE_SCHEMA
    assert {e["propellant"] for e in manifest["tables"]} == set(PAIRS)
    blocked = {b["propellant"]: b for b in manifest["blocked_pairs"]}
    assert "N2O/Ethanol" in blocked
    assert "N2O(L)" in blocked["N2O/Ethanol"]["reason"]


def test_v1_table_is_refused_with_regeneration_hint(tmp_path):
    path = tmp_path / "old_v1.npz"
    grid = np.linspace(1.0, 2.0, 4)
    np.savez(path, Pc_grid=grid * 1e6, OF_grid=grid, gamma=np.full((4, 4), 1.14),
             Tc=np.full((4, 4), 3400.0), R_gas=np.full((4, 4), 380.0),
             schema_version=np.asarray(1))
    with pytest.raises(ct.LegacyChamberTableError, match="generate_chamber_tables"):
        load_chamber_surfaces(str(path), expected_propellant="LOX/RP-1")


def test_tampered_v2_table_fails_its_content_hash(tmp_path):
    payload = _payload(_entry("LOX/RP-1"))
    with np.load(BytesIO(payload), allow_pickle=False) as dat:
        arrays = {k: np.array(dat[k]) for k in dat.files}
    arrays["Tc"] = arrays["Tc"] * (1.0 + 1e-9)
    path = tmp_path / "tampered.npz"
    np.savez(path, **arrays)
    with pytest.raises(ct.ChamberTableError, match="SHA-256"):
        load_chamber_surfaces(str(path), expected_propellant="LOX/RP-1")


def test_duplicate_metadata_key_cannot_reuse_chamber_content_hash():
    payload = _payload(_entry("LOX/RP-1"))
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    raw = arrays["metadata_json"].item()
    # Last-key-wins decoding would yield the original metadata and hash.
    arrays["metadata_json"] = raw.replace("{", '{"source_class":"synthetic",', 1)
    archive = BytesIO()
    np.savez(archive, **arrays)
    archive.seek(0)
    with pytest.raises(ct.ChamberTableError, match="duplicate JSON key 'source_class'"):
        ct.read_chamber_table(archive, label="ambiguous")


@pytest.mark.parametrize("change, message", [
    (lambda a, m: m.pop("source_class"), "source_class"),
    (lambda a, m: m.update(propellant="Other/Pair"), "reactant identity"),
    (lambda a, m: m["fields"].reverse(), "fields"),
    (lambda a, m: a.pop("holdout_Pc"), "missing arrays"),
    (lambda a, m: a.update(holdout_values=a["holdout_values"].T), "holdout_values"),
    (lambda a, m: a.update(Pe_over_Pc_fr=a["Pe_over_Pc_fr"][1:]), "Pe_over_Pc_fr"),
    (lambda a, m: a["holdout_OF"].fill(np.nan), "holdout_OF"),
    (lambda a, m: m["gates"]["grid_attempts"][-1].update(passed=False), "failed generator"),
    (lambda a, m: m["gates"]["gradients"]["per_field"].pop("Tc"), "generator metadata"),
    (lambda a, m: m["gates"]["grid_attempts"][-1].update(worst_gradient_ratio=0), "gradients"),
    (lambda a, m: m["domain"].update(OF=[0, 1]), "domain"),
    (lambda a, m: m["generator"].update(script_sha256="bogus"), "generator provenance"),
])
def test_rehashed_malformed_table_is_rejected(change, message):
    """A matching self-hash alone cannot establish schema or gate validity."""
    data = ct.read_chamber_table(BytesIO(_payload(_entry("LOX/RP-1"))), label="original")
    change(data.arrays, data.metadata)
    meta = ct.canonical_metadata_json(data.metadata)
    rebuilt = BytesIO()
    np.savez(rebuilt, **data.arrays, metadata_json=meta,
             content_sha256=ct.chamber_table_digest(data.arrays, meta))
    rebuilt.seek(0)
    with pytest.raises(ct.ChamberTableError, match=message):
        ct.read_chamber_table(rebuilt, label="invalid")


def test_external_table_transport_does_not_claim_to_be_packaged(tmp_path):
    path = tmp_path / "copy.npz"
    path.write_bytes(_payload(_entry("LOX/RP-1")))
    table = load_chamber_surfaces(path)
    assert "external" in table.transport_source
    assert "packaged" not in table.transport_source


def test_external_generated_table_replays_holdouts_even_after_rehashing(tmp_path):
    data = ct.read_chamber_table(BytesIO(_payload(_entry("LOX/RP-1"))), label="original")
    data.arrays["holdout_values"][0, 0] *= 2.0
    path = tmp_path / "modified.npz"
    ct.write_chamber_table(path, data.arrays, data.metadata)
    with pytest.raises(ct.ChamberTableError, match="holdout errors"):
        load_chamber_surfaces(path)


def test_truncated_table_raises_typed_error():
    with pytest.raises(ct.ChamberTableError, match="truncated"):
        ct.read_chamber_table(BytesIO(_payload(_entry("LOX/RP-1"))[:-100]), label="truncated")


def test_regenerate_seeded_cells_with_cea():
    """Re-solve 3 seeded grid nodes per pair with NASA CEA; agree to 1e-6."""

    pytest.importorskip("cea")
    scripts = REPO / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    generator = importlib.import_module("generate_chamber_tables")
    table_dir = REPO / "src" / "lrekit" / "data" / "cea_tables"
    report = generator.verify_cells(list(generator.PAIRS), 3, table_dir, tol=1.0e-6)
    assert report and all(r["passed"] for r in report), json.dumps(report)
