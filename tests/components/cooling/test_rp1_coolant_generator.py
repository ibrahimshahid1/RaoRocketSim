"""IBR-54 C1: the packaged RP-1 coolant table and its offline generator.

Two layers:

* without CoolProp -- the packaged table is pinned by the catalog (content and
  file SHA-256), is labelled ``derived_interim`` (NOT the Huber 2009
  surrogate), records its calibration, validation and hold-out gates, and its
  stored hold-out points (generator backend truth) are reproduced by the
  runtime evaluator to the 1e-3 gate;
* with CoolProp (skipped cleanly when absent; any version is held to the 1e-3 gate) --
  the generator's backend reproduces the packaged node values and the
  validation gates against the NIST data re-evaluate to the recorded values.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pytest

from lrekit.components.cooling import coolant_table as ctab

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "generate_rp1_coolant_table.py"


@pytest.fixture(scope="module")
def table():
    return ctab.read_packaged_table("rp1")


def test_catalog_pins_the_packaged_table(table):
    cat = ctab.read_catalog()
    entry = cat["tables"]["rp1"]
    assert entry["content_sha256"] == table.content_sha256
    assert entry["file_sha256"] == table.file_sha256
    assert entry["source_class"] == "derived_interim"
    assert table.table_id == "rp1_coolant_interim_v1"
    assert table.coolant == "rp1"
    assert ctab.coolant_table_digest(
        {"T_grid": table.T_grid, "p_grid": table.p_grid, **table.fields,
         "holdout_T": table.holdout_T, "holdout_p": table.holdout_p,
         **{f"holdout_{k}": v for k, v in table.holdout.items()},
         "field_names": np.array(ctab.COOLANT_FIELDS)}) == table.content_sha256


def test_tampered_table_is_refused(table, tmp_path):
    with np.load(table.path, allow_pickle=False) as npz:
        arrays = {k: np.array(npz[k]) for k in npz.files}
    arrays["rho"] = arrays["rho"] * (1.0 + 1e-9)
    bad = tmp_path / "rp1_tampered.npz"
    np.savez(bad, **arrays)
    with pytest.raises(ctab.CoolantTableError, match="content sha256"):
        ctab.read_coolant_table(bad)


@pytest.mark.parametrize("broken", [None, "{", "[]", "{}", '{"tables": {}}'])
def test_broken_catalog_does_not_select_constant_mode(tmp_path, broken):
    path = tmp_path / "catalog.json"
    if broken is not None:
        path.write_text(broken)
    with pytest.raises(ctab.CoolantTableError):
        ctab.packaged_coolants(path)


def test_misnamed_required_entry_does_not_select_constant_mode(tmp_path):
    catalog = ctab.read_catalog()
    catalog["tables"]["RP-1"] = catalog["tables"].pop("rp1")
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ctab.CoolantTableError, match="rp1"):
        ctab.packaged_coolants(path)


def test_duplicate_table_members_are_rejected(table, tmp_path):
    path = tmp_path / "ambiguous.npz"
    shutil.copyfile(table.path, path)
    with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("metadata_json.npy", archive.read("metadata_json.npy"))
    with pytest.raises(ctab.CoolantTableError, match="duplicate"):
        ctab.read_coolant_table(path)


def test_duplicate_coolant_metadata_key_is_rejected(table, tmp_path):
    path = tmp_path / "ambiguous.npz"
    with np.load(table.path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    raw = arrays["metadata_json"].item()
    arrays["metadata_json"] = raw.replace("{", '{"source_class":"other",', 1)
    np.savez(path, **arrays)
    with pytest.raises(ctab.CoolantTableError, match="duplicate JSON key 'source_class'"):
        ctab.read_coolant_table(path)


def test_duplicate_coolant_catalog_key_is_rejected(tmp_path):
    path = tmp_path / "catalog.json"
    raw = ctab.CATALOG_PATH.read_text(encoding="utf-8")
    path.write_text(raw.replace("{", '{"tables":{},', 1), encoding="utf-8")
    with pytest.raises(ctab.CoolantTableError, match="duplicate JSON key 'tables'"):
        ctab.packaged_coolants(path)


@pytest.mark.parametrize("defect", [
    "source_class", "domain", "sidecar", "sidecar_status_type", "file_sha256",
])
def test_catalog_and_sidecar_must_match_pinned_table(tmp_path, table, defect):
    catalog = ctab.read_catalog()
    entry = catalog["tables"]["rp1"]
    shutil.copyfile(table.path, tmp_path / entry["file"])
    metadata = dict(table.metadata)
    if defect == "sidecar":
        metadata["label"] = "incorrect"
    elif defect == "sidecar_status_type":
        metadata["holdout_gate"] = {**metadata["holdout_gate"], "pass": 1}
    else:
        entry[defect] = None
    (tmp_path / entry["metadata"]).write_text(json.dumps(metadata))
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ctab.CoolantTableError, match=defect.split("_status_type")[0]):
        ctab.read_packaged_table("rp1", path)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_nonfinite_json_metadata_is_rejected(tmp_path, table, literal):
    with np.load(table.path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = str(arrays["metadata_json"])
    arrays["metadata_json"] = np.asarray(
        metadata.rstrip()[:-1] + f', "diagnostic": {literal}' + "}"
    )
    path = tmp_path / "modified.npz"
    np.savez(path, **arrays)
    with pytest.raises(ctab.CoolantTableError, match="nonfinite JSON number"):
        ctab.read_coolant_table(path)


@pytest.mark.parametrize("defect", ["units", "fields", "axes", "holdout_gate",
                                    "holdout_max", "holdout_missing", "holdout_peak",
                                    "source_class", "generator", "validation", "missing_check",
                                    "short_holdout",
                                    "holdout_T", "holdout_p", "holdout_mu"])
def test_self_hashed_table_still_needs_a_consistent_schema(table, tmp_path, defect):
    with np.load(table.path, allow_pickle=False) as npz:
        arrays = dict(npz)
    meta = json.loads(str(arrays["metadata_json"]))
    if defect == "units":
        meta["units"]["p_grid"] = "bar"
    elif defect == "fields":
        meta["fields"].reverse()
    elif defect == "axes":
        meta["axes"]["y"]["max"] *= 2
    elif defect == "holdout_gate":
        meta["holdout_gate"]["pass"] = False
    elif defect == "holdout_max":
        gate = meta["holdout_gate"]
        gate["per_field"]["mu"]["max"] = 2 * gate["tol_rel_max"]
    elif defect == "holdout_missing":
        del meta["holdout_gate"]["per_field"]["w"]
    elif defect == "holdout_peak":
        meta["holdout_gate"]["per_field"]["cp"]["argmax_p_Pa"] = -1
    elif defect == "source_class":
        meta["source_class"] = "measured"
    elif defect == "generator":
        del meta["generator"]["sha256"]
    elif defect == "validation":
        meta["validation"]["outcalt_table1_density"]["pass"] = False
    elif defect == "missing_check":
        del meta["validation"]["outcalt_table1_density"]
    elif defect == "short_holdout":
        # Keep all recorded maxima while violating the generator's minimum count.
        gate = meta["holdout_gate"]
        keep = np.isin(arrays["holdout_T"], [v["argmax_T_K"] for v in gate["per_field"].values()])
        for name in arrays:
            if name.startswith("holdout_"):
                arrays[name] = arrays[name][keep]
        gate["n"] = int(keep.sum())
    elif defect == "holdout_p":
        arrays["holdout_p"] = arrays["holdout_p"][:-1]
    else:
        arrays[defect][0] = np.nan
    meta["content_sha256"] = ctab.coolant_table_digest(arrays)
    arrays["metadata_json"] = np.array(json.dumps(meta))
    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)
    with pytest.raises(ctab.CoolantTableError):
        ctab.read_coolant_table(path)


def test_metadata_records_provenance_label_and_gates(table):
    meta = table.metadata
    assert meta["source_class"] == "derived_interim"
    assert "NOT" in meta["label"] or "not" in meta["label"].lower()
    gen = meta["generator"]
    for key in ("script", "sha256", "git_commit", "python", "numpy", "scipy"):
        assert gen[key]
    model = meta["model"]
    assert "CoolProp" in json.dumps(model)
    # every calibration and validation gate recorded as passed
    gates = {k: v.get("pass") for k, v in meta["validation"].items()
             if isinstance(v, dict) and "pass" in v}
    assert gates and all(gates.values()), gates
    assert meta["validation"]["monotonicity_pass"]
    ho = meta["holdout_gate"]
    assert ho["pass"] and ho["n"] >= 400 and ho["tol_rel_max"] <= 1e-3
    for field in ctab.COOLANT_FIELDS:
        assert ho["per_field"][field]["max"] <= 1e-3
    # domain policy: single-phase supercritical floor
    assert table.p_grid[0] == pytest.approx(2.3e6)
    assert table.T_grid[0] == pytest.approx(270.0)
    assert table.T_grid[-1] == pytest.approx(800.0)
    # cp is flagged as a single literature point (no public measured RP-1 cp)
    assert meta["measured_envelope"]["cp"]["T_K"][0] == meta["measured_envelope"]["cp"]["T_K"][1]


def test_runtime_evaluator_reproduces_stored_holdout(table):
    from lrekit.optimization.coolant_properties import load_coolant_table

    surfaces = load_coolant_table(coolant="rp1")
    out = surfaces.evaluate_host(table.holdout_T, table.holdout_p, strict=True)
    assert out["status"] == "ok" and out["clamped_count"] == 0
    for field in ctab.COOLANT_FIELDS:
        rel = np.abs(np.asarray(out[field]) / table.holdout[field] - 1.0)
        assert rel.max() <= 1e-3, (field, rel.max())
        # the runtime spline equals the generator's scipy mirror: the recorded
        # max error is reproduced, not merely bounded
        assert rel.max() == pytest.approx(
            table.metadata["holdout_gate"]["per_field"][field]["max"], rel=1e-6, abs=1e-12)


# --------------------------------------------------------------------------- #
# Generator-side checks (need CoolProp; skipped cleanly when absent)          #
# --------------------------------------------------------------------------- #
def _generator():
    pytest.importorskip("scipy")
    cp = pytest.importorskip("CoolProp")
    import sys
    name = "_lrekit_gen_rp1_coolant_table"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod          # dataclasses resolve their module
        spec.loader.exec_module(mod)
    return mod, cp


def test_generator_backend_reproduces_packaged_nodes(table):
    # No version skip: a different CoolProp version is compared at the same
    # 1e-3 generator gate (CoolProp 7.2.0 reproduces the 8.1.0-generated nodes
    # to <= 1.2e-7 relative, identical calibration -- IBR-54 probe
    # builds/ibr54/coolant/r2/probe_cp72.log), so a drift beyond the gate in a
    # future CoolProp release fails here instead of being skipped.
    gen, cp = _generator()
    recorded = table.metadata["model"]["reference_fluid"].get("coolprop_version", "")
    print(f"CoolProp {cp.__version__} vs table's {recorded}")
    data = gen.load_reference_data()
    cal, _ = gen.calibrate(data)
    be = gen.EcsDodecaneBackend(cal)
    rng = np.random.default_rng(7)
    idx_T = rng.integers(0, table.T_grid.size, 40)
    idx_p = rng.integers(0, table.p_grid.size, 40)
    for i, j in zip(idx_T, idx_p):
        st = be.state(float(table.T_grid[i]), float(table.p_grid[j]))
        for field in ctab.COOLANT_FIELDS:
            assert st[field] == pytest.approx(table.fields[field][i, j], rel=1e-3)


def test_generator_refuses_the_unimplemented_huber_backend():
    gen, _ = _generator()
    with pytest.raises(NotImplementedError, match="OWNER ACTION"):
        gen.Huber2009RefpropFilesBackend()
