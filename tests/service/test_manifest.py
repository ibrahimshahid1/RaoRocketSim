"""The shared file classifier, summary split and sub-assemblies (IBR-50, plan §1.5, §5, §6).

Fast unit tests on synthetic trees in ``tmp_path``, static checks against the
runner at 391385c (read as text, never imported), and one test over the real
``builds/_archive_2026-11-05/tests/13kn_sl_full`` (read-only; skipped when
the archive is absent).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import struct
from pathlib import Path

import pytest

import lrekit
from lrekit.service import manifest
from lrekit.service.manifest import (
    STAGE_RULES,
    UNKNOWN_FORMAT,
    UNOWNED_FRAGMENT,
    ArtifactRecord,
    Fidelity,
    Frame,
    artifact_format,
    artifact_stage,
    classify,
    classify_tree,
    derive_glb,
    dimension_basis_from_sidecar,
    split_summary,
    viewer_derivative_candidates,
)
from lrekit.service.stage_ids import LEGACY_STAGE_ORDER, STAGE_IDS, STAGE_RUNNER_LINES
from lrekit.service.subassemblies import (
    PART_IDS,
    PART_KEY_TO_PART_ID,
    PART_SUPPORTED_FIDELITY,
    SUBASSEMBLIES,
    candidate_artifacts,
    interference_from_summary,
    resolve_builtin_memberships,
    resolve_membership,
    tag_members,
)

SRC = Path(lrekit.__file__).resolve().parent.parent
RUNNER_LINES = (SRC / "lrekit" / "application" / "runner.py").read_text(encoding="utf-8").splitlines()


def _archive() -> Path | None:
    """``builds/_archive_2026-11-05`` of this checkout or of an enclosing one (worktrees)."""

    for parent in (SRC, *SRC.parents):
        candidate = parent / "builds" / "_archive_2026-11-05"
        if candidate.is_dir():
            return candidate
    return None


ARCHIVE = _archive()
SL_FULL = ARCHIVE / "tests" / "13kn_sl_full" if ARCHIVE else None

LREKIT_STL_HEADER = b"LREKit nozzle"
OCCT_STL_HEADER = b"STL Exported by Open CASCADE Technology"


# --------------------------------------------------------------------------- #
# helpers                                                                       #
# --------------------------------------------------------------------------- #

def _stl(path: Path, header: bytes, scale: float = 1.0) -> Path:
    """A one-triangle binary STL with *header*."""

    path.parent.mkdir(parents=True, exist_ok=True)
    body = struct.pack("<12fH", 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale, 0.0, 0)
    path.write_bytes(header.ljust(80, b"\0") + struct.pack("<I", 1) + body)
    return path


def _step(path: Path, unit_statement: str | None = "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )",
          filler: int = 0) -> Path:
    """A minimal STEP text with an optional length-unit statement near the end (as OCCT writes)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["ISO-10303-21;", "HEADER;", "ENDSEC;", "DATA;"]
    lines += [f"#{i} = CARTESIAN_POINT('',(0.,0.,{i}.));" for i in range(1, filler + 1)]
    if unit_statement is not None:
        lines.append(f"#{filler + 1} = {unit_statement};")
    lines += ["ENDSEC;", "END-ISO-10303-21;"]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _build_tree(root: Path) -> Path:
    """A small runner-shaped --out with every case the classifier distinguishes."""

    _write(root / "summary.json", json.dumps({"backend": "jax"}))
    _write(root / "contour.csv", "x,r\n0,1\n")
    _write(root / "profile.png")
    _write(root / "separation_contour.png")
    _write(root / "bde_diagnostics.png")
    _step(root / "wall.step")
    _stl(root / "wall.stl", LREKIT_STL_HEADER)
    _write(root / "wall.cad.json", json.dumps({
        "schema": "raosim.cad_export.v1", "artifact": "wall.step",
        "neutral_file_linear_unit": "mm",
        "dim_records": [
            {"key": "wall_thickness", "class": "SOLVED"},
            {"key": "flange_od", "class": "HEURISTIC"},
            {"key": "cosmetic_chamfer", "class": "PLACEHOLDER", "load_bearing": False},
            {"key": "bad", "class": "GUESS"},
        ],
    }))
    _stl(root / "jacket.stl", LREKIT_STL_HEADER)
    _stl(root / "regen.stl", b"regen_nozzle")
    _write(root / "regen_3d.png")
    _write(root / "pintle.json", "{}")
    _step(root / "pintle" / "pintle_tip.step")
    _stl(root / "pintle" / "pintle_parts" / "pintle_tip.stl", OCCT_STL_HEADER)
    _stl(root / "pintle" / "pintle_reference.stl", OCCT_STL_HEADER)
    _write(root / "injector_spray.png")
    brep = root / "pump" / "pump_brep"
    _step(brep / "fuel_impeller.step")
    _stl(brep / "fuel_impeller.stl", OCCT_STL_HEADER)
    _step(brep / "fuel_pump.step")
    _stl(brep / "fuel_shaft.stl", OCCT_STL_HEADER)  # an STL-only B-rep part
    _write(brep / "pump_cad_units.json", json.dumps({
        "schema": "raosim.cad_units.v1", "neutral_file_linear_unit": "mm",
        "files": {"fuel_impeller.step": "mm", "fuel_impeller.stl": "mm", "fuel_shaft.stl": "mm"},
    }))
    _stl(root / "pump" / "pump_parts" / "fuel_impeller.stl", LREKIT_STL_HEADER)
    _write(root / "weird.bin")
    _write(root / "case" / "controlDict")
    _write(root / ".DS_Store")
    return root


def _by_path(records) -> dict[str, ArtifactRecord]:
    return {r.path: r for r in records}


def _record(path: str, part_key: str | None, *, role: str = "cad.part", fmt: str | None = None,
            frame: Frame | None = None) -> ArtifactRecord:
    fmt = fmt or path.rsplit(".", 1)[-1]
    digest = hashlib.sha256(path.encode()).hexdigest()
    return ArtifactRecord(f"sha256:{digest}", path, 1, role, fmt, part_key=part_key, frame=frame)


# --------------------------------------------------------------------------- #
# summary split                                                                 #
# --------------------------------------------------------------------------- #

def test_split_summary_groups_owned_keys_by_stage_in_legacy_order():
    summary = {"injector": {}, "backend": "jax", "best": 1, "gamma": 1.2, "configuration_id": "x",
               "performance": {}, "config": {}}
    split = split_summary(summary)
    assert list(split) == ["S03.thermo", "S04.performance", "S05.contour", "S08.injector",
                           "S14.summary", UNOWNED_FRAGMENT]
    assert split["S05.contour"] == {"backend": "jax"}
    assert split[UNOWNED_FRAGMENT] == {"best": 1, "config": {}}
    assert list(split)[:-1] == sorted(list(split)[:-1], key=LEGACY_STAGE_ORDER.index)
    # every key lands in exactly one fragment
    assert sorted(k for frag in split.values() for k in frag) == sorted(summary)


def test_split_summary_edge_cases():
    assert split_summary(None) == {}
    assert split_summary({}) == {}
    assert UNOWNED_FRAGMENT not in split_summary({"backend": "jax"})
    assert UNOWNED_FRAGMENT not in STAGE_IDS
    assert split_summary({"zzz": 1}) == {UNOWNED_FRAGMENT: {"zzz": 1}}


# --------------------------------------------------------------------------- #
# classifier on a synthetic tree                                                #
# --------------------------------------------------------------------------- #

def test_classify_roles_components_formats_and_stages(tmp_path):
    root = _build_tree(tmp_path / "out")
    tree = classify_tree(root)
    records = _by_path(tree.artifacts)
    assert [r.path for r in tree.artifacts] == sorted(records)
    expect = {
        "summary.json": ("report", None, None, "json", "S14.summary"),
        "contour.csv": ("table", "nozzle", None, "csv", "S05.contour"),
        "separation_contour.png": ("figure", "nozzle", None, "png", "S04.performance"),
        "bde_diagnostics.png": ("figure", "nozzle", None, "png", "S12.contour_figures"),
        "wall.step": ("cad.part", "regen", "wall", "step", "S11.wall_cad"),
        "wall.stl": ("mesh", "regen", "wall", "stl", "S11.wall_cad"),       # STEP sibling
        "wall.cad.json": ("report", "regen", "wall", "json", "S11.wall_cad"),
        "jacket.stl": ("cad.part", "regen", "jacket", "stl", "S11.wall_cad"),  # no STEP: the part
        "regen.stl": ("mesh", "regen", "regen", "stl", "S11.regen_cad"),
        "pintle.json": ("report", "injector", None, "json", "S08.injector"),
        "pintle/pintle_tip.step": ("cad.part", "injector", "pintle_tip", "step",
                                   "S11.injector_package"),
        "pintle/pintle_reference.stl": ("mesh", "injector", "pintle_reference", "stl",
                                        "S11.injector_package"),
        "injector_spray.png": ("figure", "injector", None, "png", "S12.injector_figures"),
        "pump/pump_brep/fuel_impeller.step": ("cad.part", "pump.fuel", "fuel_impeller", "step",
                                              "S09.pump"),
        "pump/pump_brep/fuel_impeller.stl": ("mesh", "pump.fuel", "fuel_impeller", "stl",
                                             "S09.pump"),
        "pump/pump_brep/fuel_pump.step": ("cad.assembly", "pump.fuel", "fuel_pump", "step",
                                          "S09.pump"),
        "pump/pump_brep/fuel_shaft.stl": ("cad.part", "pump.fuel", "fuel_shaft", "stl", "S09.pump"),
        "pump/pump_parts/fuel_impeller.stl": ("mesh", "pump.fuel", "fuel_impeller", "stl",
                                              "S09.pump"),
        "weird.bin": ("other", None, None, "bin", None),
        "case/controlDict": ("other", None, None, UNKNOWN_FORMAT, None),
    }
    for path, (role, component, part_key, fmt, stage) in expect.items():
        record = records[path]
        assert (record.role, record.component, record.part_key, record.format, record.stage) == (
            role, component, part_key, fmt, stage), path
        assert record.status == "complete"
        assert record.frame is None and record.validity is None and record.configuration_id is None
        assert record.derivatives == ()


def test_classify_never_drops_a_file_and_reports_what_it_skips(tmp_path):
    root = _build_tree(tmp_path / "out")
    _write(root / "pump" / "._fuel_impeller.step")  # AppleDouble
    tree = classify_tree(root)
    on_disk = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    accounted = sorted([r.path for r in tree.artifacts] + [s.path for s in tree.skipped])
    assert accounted == on_disk
    assert {s.path: s.reason for s in tree.skipped} == {
        ".DS_Store": "macOS metadata", "pump/._fuel_impeller.step": "macOS metadata"}


def test_classify_hashes_and_sizes_match_the_bytes(tmp_path):
    root = _build_tree(tmp_path / "out")
    for record in classify(root):
        data = (root / record.path).read_bytes()
        assert record.artifact_id == "sha256:" + hashlib.sha256(data).hexdigest()
        assert record.sha256 == hashlib.sha256(data).hexdigest()
        assert record.bytes == len(data)


def test_units_come_only_from_evidence(tmp_path):
    root = _build_tree(tmp_path / "out")
    _step(root / "faceted.step", unit_statement=None)  # the hand-written faceted fallback has no unit
    units = {r.path: r.units for r in classify(root)}
    assert units["wall.step"] == {"length": "mm", "length_basis": "step_header"}
    # LREKit's own STL writers write SI arrays: metres, not mm
    assert units["wall.stl"] == {"length": "m", "length_basis": "stl_header"}
    assert units["regen.stl"] == {"length": "m", "length_basis": "stl_header"}
    assert units["pump/pump_parts/fuel_impeller.stl"] == {"length": "m", "length_basis": "stl_header"}
    # OCCT STLs: only a sidecar can say
    assert units["pump/pump_brep/fuel_impeller.stl"] == {"length": "mm", "length_basis": "unit_sidecar"}
    assert units["pump/pump_brep/fuel_shaft.stl"] == {"length": "mm", "length_basis": "unit_sidecar"}
    assert units["pintle/pintle_reference.stl"] == {}
    assert units["pintle/pintle_parts/pintle_tip.stl"] == {}
    assert units["faceted.step"] == {}
    assert units["contour.csv"] == {}


def test_step_unit_split_across_chunks_and_non_si_units(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "_HASH_CHUNK", 64)  # force many chunk boundaries
    paths = {
        "milli.step": _step(tmp_path / "milli.step", filler=40),
        "metre.step": _step(tmp_path / "metre.step", "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )", 7),
        "inch.step": _step(tmp_path / "inch.step",
                           "( CONVERSION_BASED_UNIT('INCH',#9) LENGTH_UNIT() NAMED_UNIT(#8) )", 3),
        "plane.step": _step(tmp_path / "plane.step",
                            "( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )", 3),
    }
    units = {r.path: r.units.get("length") for r in classify(tmp_path)}
    assert units == {"milli.step": "mm", "metre.step": "m", "inch.step": "in", "plane.step": None}
    assert len(paths["milli.step"].read_bytes()) > 10 * 64


def test_sidecar_sets_the_subject_dimension_basis(tmp_path):
    root = _build_tree(tmp_path / "out")
    records = _by_path(classify(root))
    basis = records["wall.step"].dimension_basis
    assert basis is not None and basis.sidecar == "wall.cad.json"
    assert basis.counts == {"SOLVED": 1, "HEURISTIC": 1, "PLACEHOLDER": 1}
    assert basis.load_bearing_blockers == ("flange_od",)
    assert records["wall.stl"].dimension_basis is None
    # 391385c sidecars carry no DimRecords: no basis, not an empty one
    assert dimension_basis_from_sidecar({"schema": "raosim.engine_cad.v1"}, "e.cad.json") is None
    assert dimension_basis_from_sidecar([1, 2], "e.cad.json") is None


def test_fidelity_at_run_time_and_at_backfill(tmp_path):
    root = _build_tree(tmp_path / "out")
    run = _by_path(classify(root, produced_at_run=True))
    assert run["wall.step"].fidelity == Fidelity("path_only", supported_max="L2")
    assert run["pump/pump_brep/fuel_pump.step"].fidelity == Fidelity("path_only", supported_max="L2")
    assert run["contour.csv"].fidelity is None and run["regen.stl"].fidelity is None
    back = classify(root, produced_at_run=False)
    assert all(r.fidelity is not None and r.fidelity.basis == "backfilled"
               and r.fidelity.achieved is None for r in back)
    assert _by_path(back)["wall.step"].fidelity.supported_max == "L2"
    assert _by_path(back)["contour.csv"].fidelity.supported_max is None


def test_subassembly_keys_only_on_parts(tmp_path):
    records = _by_path(classify(_build_tree(tmp_path / "out")))
    assert records["pump/pump_brep/fuel_impeller.step"].subassemblies == ("fuel_pump", "full_engine")
    assert records["jacket.stl"].subassemblies == ("thrust_chamber", "full_engine")
    for path in ("pump/pump_brep/fuel_impeller.stl", "pump/pump_parts/fuel_impeller.stl",
                 "pump/pump_brep/fuel_pump.step", "regen.stl", "contour.csv"):
        assert records[path].subassemblies == (), path


def test_partial_stages_mark_in_flight_artifacts(tmp_path):
    records = _by_path(classify(_build_tree(tmp_path / "out"), partial_stages=("S09.pump",)))
    assert records["pump/pump_brep/fuel_impeller.step"].status == "partial"
    assert records["wall.step"].status == "complete"
    with pytest.raises(ValueError):
        classify(tmp_path / "out", partial_stages=("pump",))


def test_files_a_later_stage_redraws_are_partial_when_it_was_in_flight(tmp_path):
    root = tmp_path / "out"
    for name in ("cooling_profile.png", "channel_march.png", "cross_section.png",
                 "structural_life.png", "contour.csv"):
        _write(root / name)
    records = _by_path(classify(root, partial_stages=("S08.injector",)))
    assert {path: r.status for path, r in records.items()} == {
        "cooling_profile.png": "partial", "channel_march.png": "partial",
        "cross_section.png": "partial", "structural_life.png": "partial", "contour.csv": "complete"}
    # the redraws are real at 391385c (S08 spray c* fixed point)
    runner = "\n".join(RUNNER_LINES)
    for name in manifest.ARTIFACT_ALSO_WRITTEN_BY:
        assert runner.count(f'save_path=args.out / "{name}"') >= 2, name
    for key in ("performance", "thrust_closure"):
        assert f'summary["{key}"].update(' in runner
        assert manifest.SUMMARY_KEY_ALSO_WRITTEN_BY[key] == ("S08.injector",)


@pytest.mark.parametrize("relpath, role", [
    ("log.foamRun.gz", "log"),
    ("case/log.blockMesh", "log"),
    ("x/postProcessing.tar.gz", "other"),
    ("bundle.zip", "other"),
    ("cases/a/run_slurm.sbatch", "report"),
    ("cases/a/Allrun.sh", "report"),
    ("cea_tables/lox_rp1.npz", "table"),
    ("sims/key_fields/U.gz", "field"),
    ("a/b.gz", "field"),
])
def test_cfd_classifier_rules(relpath, role):
    assert manifest.match_rule(relpath).role == role


def test_symlinks(tmp_path):
    root = tmp_path / "out"
    _write(root / "contour.csv")
    outside = _write(tmp_path / "secret.txt", "do not publish")
    (root / "inside_link.csv").symlink_to(root / "contour.csv")
    (root / "escape.txt").symlink_to(outside)
    (root / "broken.txt").symlink_to(tmp_path / "missing")
    (root / "loop").symlink_to(root, target_is_directory=True)
    tree = classify_tree(root)
    assert [r.path for r in tree.artifacts] == ["contour.csv", "inside_link.csv"]
    assert {s.path: s.reason for s in tree.skipped} == {
        "broken.txt": "broken symlink",
        "escape.txt": "symlink leaves the artifact root",
        "loop": "directory symlink (not followed)",
    }


def test_classify_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        classify(tmp_path / "missing")
    with pytest.raises(NotADirectoryError):
        classify(_write(tmp_path / "file.txt"))


def test_classify_does_not_write(tmp_path):
    root = _build_tree(tmp_path / "out")
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}
    classify(root)
    assert {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")} == before


def test_artifact_format():
    assert artifact_format("a/b.STEP") == "step"
    assert artifact_format("b.stp") == "step"
    assert artifact_format("wall.cad.json") == "json"
    assert artifact_format("U.gz") == "gz"
    assert artifact_format("0.0164") == UNKNOWN_FORMAT
    assert artifact_format("Makefile") == UNKNOWN_FORMAT
    assert artifact_format(".DS_Store") == UNKNOWN_FORMAT
    assert artifact_format("run.fdb_latexmk") == UNKNOWN_FORMAT


def test_older_layouts_get_components():
    for relpath, role, component, part_key in (
            ("holes/pintle_body.step", "cad.part", "injector", "pintle_body"),
            ("slots/injector_assembly_machined.step", "cad.assembly", "injector", "injector_assembly"),
            ("pintle.step", "cad.assembly", "injector", "pintle"),
            ("pintle_stl/hollow_pintle_body.stl", "cad.part", "injector", "hollow_pintle_body"),
            ("rao_nozzle_profile.csv", "table", "nozzle", None),
            ("sims/key_fields/L1/Ma.gz", "field", "nozzle", None),
            ("pintle/pintle_assembly.step", "cad.assembly", "injector", "pintle_assembly")):
        rule = manifest.match_rule(relpath)
        stem = Path(relpath).name.split(".", 1)[0]
        assert (rule.role, rule.component,
                stem if rule.part_key == "{stem}" else rule.part_key) == (role, component, part_key)
    assert PART_KEY_TO_PART_ID["hollow_pintle_body"] == "injector.pintle_post"


# --------------------------------------------------------------------------- #
# stage attribution pinned to the runner at 391385c                             #
# --------------------------------------------------------------------------- #

def _ranges(stage: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", STAGE_RUNNER_LINES[stage])]


def test_stage_rules_match_the_runner_block_that_writes_each_file():
    """The first ``args.out / "<name>"`` (or plot-table entry) of each literal name lies in its stage's block."""

    checked = 0
    for pattern, stage in STAGE_RULES:
        assert stage in STAGE_IDS, pattern
        if any(ch in pattern for ch in "*?[") or stage == "S14.summary":
            continue
        hits = [n for n, line in enumerate(RUNNER_LINES, start=1)
                if f'"{pattern}"' in line
                and ("args.out" in line or line.strip().startswith('("plot_'))]
        if not hits:  # pre-391385c layouts (pintle.step) and sidecars the runner never names
            continue
        assert any(a <= hits[0] <= b for a, b in _ranges(stage)), (pattern, stage, hits[0])
        checked += 1
    assert checked >= 18  # 19 literal names at 391385c


def test_regen_step_belongs_to_wall_cad_not_regen_cad():
    line = next(n for n, text in enumerate(RUNNER_LINES, start=1)
                if 'regen_step_path = args.out / "regen.step"' in text)
    assert any(a <= line <= b for a, b in _ranges("S11.wall_cad"))
    assert artifact_stage("regen.step") == "S11.wall_cad"
    assert artifact_stage("regen.stl") == "S11.regen_cad"
    assert artifact_stage("results/figures/profile.png") is None


def test_lrekit_stl_writers_still_write_these_headers():
    """``stl_header`` units rely on these exact writer headers (metres, SI arrays)."""

    export = (SRC / "lrekit" / "geometry" / "export.py").read_text(encoding="utf-8")
    cooling = (SRC / "lrekit" / "components" / "cooling" / "geometry.py").read_text(encoding="utf-8")
    assert 'header = b"LREKit nozzle"' in export
    assert 'name: str = "regen_nozzle"' in cooling
    # plus the same writer's header before the 30c9e02 rename and the older
    # rao_wall writer, both metres (review 2026-12-13, measured spans)
    assert manifest._SI_STL_HEADERS == (b"LREKit nozzle", b"regen_nozzle", b"RaoRocketSim nozzle",
                                        b"rao_wall")


# --------------------------------------------------------------------------- #
# viewer hook                                                                   #
# --------------------------------------------------------------------------- #

def test_viewer_derivative_candidates_and_glb_hook(tmp_path):
    root = _build_tree(tmp_path / "out")
    _stl(root / "zz_copy" / "regen.stl", b"regen_nozzle")  # byte-identical to regen.stl
    records = classify(root)
    picked = viewer_derivative_candidates(records)
    paths = [r.path for r in picked]
    assert "regen.stl" in paths and "zz_copy/regen.stl" not in paths  # first path wins
    assert "contour.csv" not in paths and "wall.cad.json" not in paths
    assert len({r.artifact_id for r in picked}) == len(picked)
    with pytest.raises(NotImplementedError, match="M3"):
        derive_glb(picked[0], artifact_root=root, viewer_dir=tmp_path / "viewer")


# --------------------------------------------------------------------------- #
# sub-assemblies                                                                #
# --------------------------------------------------------------------------- #

def _manifest_fidelity_from_source() -> dict[str, str]:
    """``ENGINE_PART_MANIFEST`` read with ``ast`` (importing optimization pulls in JAX)."""

    tree = ast.parse((SRC / "lrekit" / "optimization" / "build.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.target.id == "ENGINE_PART_MANIFEST"):
            return {call.args[0].value: "L" + call.args[3].attr.split("_")[0][1:]
                    for call in node.value.elts}
    raise AssertionError("ENGINE_PART_MANIFEST not found")


def test_part_supported_fidelity_matches_the_part_manifest():
    assert PART_SUPPORTED_FIDELITY == _manifest_fidelity_from_source()
    assert tuple(PART_SUPPORTED_FIDELITY) == PART_IDS


def test_resolve_membership_picks_one_member_per_part_key():
    records = [
        _record("pintle/pintle_parts/pintle_tip.stl", "pintle_tip"),
        _record("pintle/pintle_tip.step", "pintle_tip"),
        _record("deep/er/pintle_body.step", "pintle_body"),
        _record("deep/pintle_body.step", "pintle_body"),
        _record("pintle/faceplate.step", "faceplate"),
        _record("pintle/pintle_reference.stl", "pintle_reference", role="mesh"),
        _record("pintle/injector_assembly_machined.step", "injector_assembly", role="cad.assembly"),
        _record("pump/pump_parts/fuel_impeller.stl", "fuel_impeller", role="mesh"),
    ]
    membership = resolve_membership(SUBASSEMBLIES["injector_assembly"], records)
    assert [(m.part_id, m.path) for m in membership.members] == [
        ("injector.faceplate", "pintle/faceplate.step"),
        ("injector.pintle_post", "deep/pintle_body.step"),
        ("injector.pintle_tip", "pintle/pintle_tip.step"),
    ]
    assert membership.missing_part_ids == ("injector.body", "injector.orifice_plate")
    assert membership.placement_basis == "none"
    assert membership.interference.checked is False
    empty = resolve_membership(SUBASSEMBLIES["fuel_pump"], records)
    assert empty.members == () and empty.missing_part_ids == ("feed.fuel_pump",)
    assert empty.placement_basis == "none"


def test_tag_members_makes_the_tags_agree_with_the_members():
    """Review 2026-12-13: a duplicate part file kept the tag of a member it is not."""

    import dataclasses

    records = [
        dataclasses.replace(_record("pintle/pintle_parts/pintle_tip.stl", "pintle_tip"),
                            subassemblies=("injector_assembly", "full_engine")),
        dataclasses.replace(_record("pintle/pintle_tip.step", "pintle_tip"),
                            subassemblies=("injector_assembly", "full_engine")),
        _record("pintle/faceplate.step", "faceplate"),
        _record("contour.csv", None, role="table"),
    ]
    candidates = candidate_artifacts(SUBASSEMBLIES["injector_assembly"], records)
    assert [r.path for r in candidates] == [r.path for r in records[:3]]
    memberships = [resolve_membership(SUBASSEMBLIES[key], records)
                   for key in ("injector_assembly", "full_engine")]
    tagged = {r.path: r.subassemblies for r in tag_members(records, memberships)}
    assert tagged == {
        "pintle/pintle_parts/pintle_tip.stl": (),
        "pintle/pintle_tip.step": ("injector_assembly", "full_engine"),
        "pintle/faceplate.step": ("injector_assembly", "full_engine"),
        "contour.csv": (),
    }
    again = tag_members(tag_members(records, memberships), memberships)
    assert {r.path: r.subassemblies for r in again} == tagged


def test_placement_basis_is_the_weakest_member():
    placeholder = Frame("engine", "placeholder")
    derived = Frame("engine", "interface_derived")
    d = SUBASSEMBLIES["thrust_chamber"]
    both_derived = [_record("wall.step", "wall", frame=derived), _record("jacket.step", "jacket", frame=derived)]
    assert resolve_membership(d, both_derived).placement_basis == "interface_derived"
    mixed = [_record("wall.step", "wall", frame=derived), _record("jacket.step", "jacket", frame=placeholder)]
    assert resolve_membership(d, mixed).placement_basis == "placeholder"
    one_unplaced = [_record("wall.step", "wall", frame=derived), _record("jacket.step", "jacket")]
    assert resolve_membership(d, one_unplaced).placement_basis == "none"


def _audit(*pairs, status="pass"):
    return {"passed": status == "pass", "status": status,
            "maximum_overlap_mm3": max((p[2] for p in pairs), default=0.0),
            "pairs": [{"components": [a, b], "overlap_mm3": v, "status": "pass"} for a, b, v in pairs]}


def test_interference_is_restricted_to_pairs_inside_the_subassembly():
    summary = {
        "engine_assembly": {"assembly_gates": {"component_interference": _audit(
            ("wall", "jacket", 0.5), ("wall", "fuel_pump", 0.0), ("fuel_pump", "shared_battery_pack", 2.0),
            ("mystery_body", "wall", 7.0))}},
        "pump_package": {"assembly_gates": {
            "fuel_component_interference": _audit(("impeller", "volute_body", 0.25), ("impeller", "motor", 3.0)),
            "oxidizer_component_interference": _audit(("impeller", "shaft", 0.1), status="failed_to_evaluate"),
        }},
    }
    check = {key: interference_from_summary(d, summary) for key, d in SUBASSEMBLIES.items()}
    assert (check["thrust_chamber"].checked, check["thrust_chamber"].max_overlap_mm3) == (True, 0.5)
    assert (check["fuel_pump"].checked, check["fuel_pump"].max_overlap_mm3) == (True, 0.25)
    assert check["ox_pump"].checked is False  # its only audit failed to evaluate
    assert check["injector_assembly"].checked is False
    # electric_drive: motor and inverter live inside the pump assemblies, so no engine pair is internal
    assert check["electric_drive"].checked is False
    assert (check["full_engine"].checked, check["full_engine"].max_overlap_mm3) == (True, 7.0)
    assert interference_from_summary(SUBASSEMBLIES["full_engine"], None).checked is False
    assert interference_from_summary(SUBASSEMBLIES["full_engine"], {"engine_assembly": "x"}).checked is False
    built = resolve_builtin_memberships([_record("wall.step", "wall")], summary=summary)
    assert [m.key for m in built] == list(SUBASSEMBLIES)
    assert built[1].interference.max_overlap_mm3 == 0.5


# --------------------------------------------------------------------------- #
# real reference build (read-only)                                              #
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(SL_FULL is None or not SL_FULL.is_dir(), reason="builds archive not present")
def test_real_13kn_sl_full_classification():
    before = sorted((p.relative_to(SL_FULL).as_posix(), p.stat().st_mtime_ns)
                    for p in SL_FULL.rglob("*") if p.is_file())
    tree = classify_tree(SL_FULL, produced_at_run=False)
    records = _by_path(tree.artifacts)
    assert len(records) == 102 and tree.skipped == ()
    assert not any(r.role == "other" for r in records.values())
    assert {r.component for r in records.values()} == {
        None, "nozzle", "regen", "injector", "pump", "pump.fuel", "pump.ox", "electrical"}
    assert [p for p, r in records.items() if r.component is None] == ["summary.json"]
    parts = [p for p, r in records.items() if r.role == "cad.part"]
    assert not any(p.startswith("pump/pump_parts/") for p in parts) and "regen.stl" not in parts
    # units: LREKit STLs are metres, OCCT pump B-rep STLs mm, every STEP declares mm
    assert records["wall.stl"].units["length"] == "m"
    assert records["regen.stl"].units["length"] == "m"
    assert records["pump/pump_parts/fuel_impeller.stl"].units["length"] == "m"
    assert records["pump/pump_brep/fuel_impeller.stl"].units == {"length": "mm", "length_basis": "unit_sidecar"}
    assert records["pintle/pintle_reference.stl"].units == {}
    assert all(r.units == {"length": "mm", "length_basis": "step_header"}
               for r in records.values() if r.format == "step")
    assert all(r.fidelity.basis == "backfilled" and r.fidelity.achieved is None for r in records.values())
    memberships = {m.key: m for m in resolve_builtin_memberships(tree.artifacts)}
    assert {m.path for m in memberships["fuel_pump"].members} == {
        f"pump/pump_brep/fuel_{b}.step" for b in ("diffuser_ring", "impeller", "inducer", "shaft",
                                                   "volute_body", "volute_casing", "volute_front_cover")}
    assert [m.path for m in memberships["thrust_chamber"].members] == ["wall.stl", "jacket.stl"]
    tips = [m.path for m in memberships["injector_assembly"].members if m.part_key == "pintle_tip"]
    assert tips == ["pintle/pintle_tip.step"]
    assert all(m.placement_basis == "none" and not m.interference.checked for m in memberships.values())
    after = sorted((p.relative_to(SL_FULL).as_posix(), p.stat().st_mtime_ns)
                   for p in SL_FULL.rglob("*") if p.is_file())
    assert after == before
