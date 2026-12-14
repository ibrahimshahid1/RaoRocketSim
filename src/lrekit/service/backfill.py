"""Builds-browser bootstrap: infer run records for existing ``builds/`` folders (plan §6).

``python -m lrekit.service.backfill <dir>...`` (and ``lrekit service
backfill <dir>...``) writes one ``manifest.inferred.json`` per directory
into app storage (``<store>/backfill/<bf-id>/``) and **never** writes into
the source directory.  It uses the same classifier as the legacy adapter
(``manifest.classify_tree(..., produced_at_run=False)``).

What a backfilled record can and cannot claim (plan §6 limits; each record
carries them in ``extra["backfill_limits"]``):

1. no argv was recorded, so there is no spec and no re-run; comparison works
   on summary fields only (``RunRecordV2.job_kind="engine"``,
   ``workflow=None``, ``submitted_job=None``);
2. hashes are taken at backfill time: every artifact has
   ``Fidelity(basis="backfilled", achieved=None)``;
3. loose parts have no placement (``frame=None``; every sub-assembly's
   ``placement_basis`` is ``none``);
4. unknown summary keys stay raw (``RunRecordV2.extra["summary_unowned"]``);
   an artifact's units are recorded only from evidence (STEP header, unit
   sidecar, LREKit's own STL headers), otherwise ``{}``: unitless STLs from
   OCCT exist in both metres and millimetres, so nothing is assumed;
5. a directory without ``summary.json`` gets ``run_status="unknown"``, and
   so does an older-schema summary that proves neither success nor failure;
6. software unknown unless ``summary.model_provenance`` says otherwise
   (``provenance=None``; at 391385c ``model_provenance`` names models, not
   a software version, so it never does).

GLB derivatives are generated lazily later and cached by source sha256
(``manifest.derive_glb`` is the M3 hook); the backfill makes none.

Standard library only; importing this module must not import JAX.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from lrekit.service._io import utc_now_iso
from lrekit.service.errors import ServiceError
from lrekit.service.manifest import (
    SUMMARY_KEY_OWNERS,
    classify_tree,
    summary_evidence,
    summary_failures,
    summary_fragments,
    summary_run_status,
)
from lrekit.service.record import RunRecordV2, StageRecord, write_manifest
from lrekit.service.stage_ids import LEGACY_ALWAYS_RUN, LEGACY_RUNNER_STAGES, legacy_index
from lrekit.service.store import (
    INFERRED_MANIFEST_FILENAME,
    backfill_dir,
    backfill_id,
    canonical_path,
    store_root,
)
from lrekit.service.subassemblies import (
    SUBASSEMBLIES,
    InterferenceCheck,
    SubassemblyMembership,
    candidate_artifacts,
    resolve_membership,
    tag_members,
)

__all__ = [
    "BACKFILL_KINDS",
    "BACKFILL_LIMITS",
    "STALE_THRESHOLD_S",
    "backfill",
    "backfill_directory",
    "detect_kind",
    "main",
    "seed_from_catalog",
]

#: What a source directory is:
#: ``runner_build`` -- the runner's ``contour.csv``, or a ``summary.json`` with at
#:                     least one runner summary key (``SUMMARY_KEY_OWNERS``);
#: ``legacy_csv``   -- a ``vNNN_*`` folder with ``metadata.txt`` + ``cli_*.csv``;
#: ``cfd_result``   -- ``builds/results/*`` (``sims/key_fields/*/{U,p,T,rho,Ma,C}.gz``,
#:                     figures, sbatch logs); figures only until mesh+field pairs exist;
#: ``unknown``      -- none of the above (still recorded, ``run_status="unknown"``).
BACKFILL_KINDS: tuple[str, ...] = ("runner_build", "legacy_csv", "cfd_result", "unknown")

#: Plan §6 limits, recorded verbatim in every inferred manifest
#: (``extra["backfill_limits"]``) so a reader of the record sees them.
BACKFILL_LIMITS: dict[str, str] = {
    "no_argv": "no build records its CLI command line: no spec, no re-run; "
               "comparison works on summary fields only",
    "hashes_at_backfill": "hashes were taken at backfill time, not at production: "
                          "fidelity basis 'backfilled', achieved null",
    "no_placement": "loose parts carry no placement; they are shown individually",
    "schema_drift": "summary keys without an owner stay raw (extra.summary_unowned); "
                    "artifact units only from evidence (STEP header, unit sidecar, LREKit STL "
                    "header), else unknown",
    "silent_failures": "a directory without summary.json, or with a summary that proves "
                       "neither success nor failure, has run_status 'unknown'",
    "software_unknown": "software unknown: provenance is null unless model_provenance "
                        "names it",
}

#: A file this much older than ``summary.json`` is listed as a stale
#: candidate: the runner never cleans ``--out`` (``mkdir(exist_ok=True)``),
#: so a build directory can mix runs (13kn_sl_full mixes 2026-07-03 and
#: 2026-07-13).  Ten minutes covers the longest single runner invocation
#: in ``builds/`` (full engine, about 4 min) with margin.
STALE_THRESHOLD_S = 600.0

_LEGACY_DIR_RE = re.compile(r"^v\d{3}_\d{8}_\d{6}")

#: Files that mark a CFD case or case set wherever they sit (depth <= 2).
_CFD_MARKERS: tuple[str, ...] = (
    "case_set_manifest.json", "raosim_shockfluid_manifest.json", "system/controlDict",
)

#: How deep below the source directory the CFD probes look.  An agent
#: workspace that happens to hold one CFD case deep inside
#: (``moc_extensions_plan_2026-11-21/opus_b/e13/cases/<case>/run_slurm.sbatch``)
#: is not itself a CFD result.
_CFD_PROBE_DEPTH = 2


def _has_runner_summary(directory: Path) -> bool:
    """``summary.json`` parses to an object with at least one runner summary key."""

    try:
        doc = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return True   # unreadable: still the runner's file name; run_status says unknown
    return isinstance(doc, Mapping) and any(key in SUMMARY_KEY_OWNERS for key in doc)


def _cfd_probe(directory: Path) -> bool:
    """A CFD marker, ``sims/``, or a ``*.sbatch`` within :data:`_CFD_PROBE_DEPTH` levels."""

    if (directory / "sims").is_dir():
        return True
    base = len(directory.parts)
    for dirpath, dirnames, filenames in os.walk(directory):
        here = Path(dirpath)
        depth = len(here.parts) - base
        if depth >= _CFD_PROBE_DEPTH:
            dirnames[:] = []
        if any(name.endswith(".sbatch") for name in filenames):
            return True
        if any((here / marker).is_file() for marker in _CFD_MARKERS):
            return True
    return False


def detect_kind(directory: Path) -> str:
    """Classify a source directory into one of :data:`BACKFILL_KINDS`.

    Rules (first match):

    1. the runner's ``contour.csv``, or a ``summary.json`` holding at least
       one runner summary key (an unreadable one counts) -> ``runner_build``
       (a build without ``summary.json``, such as ``13kn_engine``, is still a
       runner build, with ``run_status`` unknown; a research script's
       ``summary.json`` with only ``best``/``config`` keys is not);
    2. ``metadata.txt`` plus any ``cli_*.csv``, or ``metadata.txt`` in a
       ``vNNN_YYYYmmdd_HHMMSS`` folder (early and failed vNNN runs wrote no
       ``cli_*.csv``) -> ``legacy_csv``;
    3. a direct child of a ``builds/results`` directory (plan §6 maps
       ``builds/results/*`` to CFD results), a top-level ``sims/``, or, within
       two levels, a ``*.sbatch``, ``case_set_manifest.json``,
       ``raosim_shockfluid_manifest.json`` or OpenFOAM ``system/controlDict``
       -> ``cfd_result``;
    4. else ``unknown``.

    Read-only.  Errors: ``NotADirectoryError`` if *directory* is not a
    directory.
    """

    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"not a directory: {directory}")
    if (directory / "contour.csv").is_file() or (
            (directory / "summary.json").is_file() and _has_runner_summary(directory)):
        return "runner_build"
    if (directory / "metadata.txt").is_file() and (
            any(directory.glob("cli_*.csv")) or _LEGACY_DIR_RE.match(directory.name)):
        return "legacy_csv"
    parent = directory.parent
    if parent.name.lower() == "results" and parent.parent.name.lower() == "builds":
        return "cfd_result"
    if _cfd_probe(directory):
        return "cfd_result"
    return "unknown"


def _json_safe(value: Any) -> Any:
    """*value* with non-finite floats spelled as strings (``"NaN"``, ``"Infinity"``).

    The runner writes ``summary.json`` with ``json.dumps`` defaults, which
    emit ``NaN``/``Infinity``; the manifest writer refuses them
    (``allow_nan=False``), so raw unowned values are kept as the strings
    the source file used rather than dropped.
    """

    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _iso_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")


def _label(source: Path) -> str:
    """Path relative to the nearest ancestor named ``builds``, else the directory name."""

    for parent in source.parents:
        if parent.name.lower() == "builds":
            return source.relative_to(parent).as_posix()
    return source.name or str(source)


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _read_summary(source: Path) -> tuple[Mapping[str, Any] | None, list[str]]:
    """Parsed top-level ``summary.json`` (a mapping) or ``None``, plus warnings."""

    path = source / "summary.json"
    if not path.is_file():
        return None, []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return None, [f"summary.json is not valid JSON ({exc}); run_status unknown"]
    if not isinstance(doc, Mapping):
        return None, [f"summary.json is a {type(doc).__name__}, not an object; run_status unknown"]
    return doc, []


def _stages(summary: Mapping[str, Any] | None, run_status: str,
            artifact_stages: Iterable[str] = ()) -> tuple[StageRecord, ...]:
    """``stages[]`` of a backfilled runner build (``source="backfill"``).

    No banners exist after the fact, so evidence is
    ``manifest.summary_evidence`` plus *artifact_stages*: the stages of
    artifacts that are not stale candidates (written within
    :data:`STALE_THRESHOLD_S` of ``summary.json``, so by the same run), which
    is how ``S12.contour_figures`` and ``S04.performance`` (no summary key of
    their own) are seen.  ``S14.summary`` never counts from an artifact:
    ``summary.json`` is also written by the early exits.  Evidenced and implied
    (``LEGACY_ALWAYS_RUN`` before the latest evidenced stage) stages are
    ``succeeded``; each ``summary_failures`` stage is ``failed`` with the
    marker's error; ``S14.summary`` is ``succeeded`` only when the run is.
    Other stages: ``failed`` run -> ``blocked`` after the latest marker,
    ``skipped`` before it; ``succeeded`` run -> ``skipped``; ``unknown``
    run -> omitted (nothing can be said).  ``S11.viewer`` is the service's
    own stage and never appears.
    """

    if summary is None:
        return ()
    evidence = summary_evidence(summary)
    failures = {f.stage: f for f in summary_failures(summary)}
    fragments, _unowned = summary_fragments(summary)
    stages = LEGACY_RUNNER_STAGES
    from_artifacts = set(artifact_stages) - {"S14.summary"}
    evidenced = {s for s in stages if s in evidence or s in from_artifacts}
    if run_status == "succeeded":
        evidenced.add("S14.summary")
    latest = max((legacy_index(s) for s in evidenced), default=-1)
    # S14.summary is last, so it is never implied: only a succeeded run evidences it
    implied = {s for s in LEGACY_ALWAYS_RUN if s in stages and legacy_index(s) < latest}
    last_marker = max((legacy_index(s) for s in failures), default=-1)

    records: list[StageRecord] = []
    for stage in stages:
        if stage in failures:
            status, error = "failed", failures[stage].error
        elif stage in evidenced or stage in implied:
            status, error = "succeeded", None
        elif run_status == "failed":
            status = "blocked" if legacy_index(stage) > last_marker else "skipped"
            error = None
        elif run_status == "succeeded":
            status, error = "skipped", None
        else:
            continue
        records.append(StageRecord(
            id=stage, status=status, error=error,
            summary_keys=tuple(fragments.get(stage, {})), source="backfill",
        ))
    return tuple(records)


def _generations(paths_mtimes: Sequence[tuple[str, float]]) -> list[list[tuple[str, float]]]:
    """Group ``(path, mtime)`` pairs into runs: a gap over :data:`STALE_THRESHOLD_S` starts a new one.

    Oldest generation first.  One runner invocation writes its files within
    minutes (the full engine takes about 4 min), so files of one run never
    straddle a ten-minute gap.
    """

    ordered = sorted(paths_mtimes, key=lambda item: (item[1], item[0]))
    groups: list[list[tuple[str, float]]] = []
    for item in ordered:
        if groups and item[1] - groups[-1][-1][1] <= STALE_THRESHOLD_S:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _resolve_memberships(source: Path, artifacts: Sequence[Any], summary: Mapping[str, Any] | None,
                         stale: set[str], stages: Sequence[StageRecord],
                         ) -> tuple[tuple[SubassemblyMembership, ...], dict[str, str]]:
    """Built-in memberships of a backfilled build that never overlay two design generations.

    Per sub-assembly, from its candidates (``subassemblies.candidate_artifacts``):

    * **current run** -- candidates that are not stale (written within
      :data:`STALE_THRESHOLD_S` of ``summary.json``) and whose producing
      stage is not ``blocked``/``skipped`` in this record: when any exist,
      only they are resolved;
    * otherwise, when every candidate is left over from earlier runs, only
      the **newest generation** of them (:func:`_generations` by mtime) is
      resolved, its ``interference`` is unchecked (the summary's audit
      describes the run that wrote it, not those files), and a note says so.

    13kn_sl_full: ``injector_assembly`` -> the 2026-07-03 22:03 coaxial set
    only (not the 07-02 reference STLs nor the 07-03 18:40 machined set);
    ``fuel_pump`` -> the 07-13 B-rep set only (not the 07-03 volute casing).
    Returns ``(memberships, {key: note})``.
    """

    blocked = {s.id for s in stages if s.status in ("blocked", "skipped")}
    memberships: list[SubassemblyMembership] = []
    notes: dict[str, str] = {}
    for definition in SUBASSEMBLIES.values():
        candidates = candidate_artifacts(definition, artifacts)
        current = [a for a in candidates if a.path not in stale and a.stage not in blocked]
        if current or not candidates:
            memberships.append(resolve_membership(definition, current, summary=summary))
            continue
        mtimes = [(a.path, (source / a.path).stat().st_mtime) for a in candidates]
        newest = _generations(mtimes)[-1]
        chosen = {path for path, _mtime in newest}
        membership = resolve_membership(definition, [a for a in candidates if a.path in chosen],
                                        summary=None)
        memberships.append(dataclasses.replace(membership, interference=InterferenceCheck()))
        first = datetime.fromtimestamp(newest[0][1], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        last = datetime.fromtimestamp(newest[-1][1], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        notes[definition.key] = (
            f"no candidate comes from the run that wrote summary.json; members are the newest of "
            f"{len(_generations(mtimes))} earlier generation(s) ({len(newest)} of {len(candidates)} "
            f"candidate files, written {first} to {last}); interference not checked")
    return tuple(memberships), notes


def backfill_directory(source: Path, *, store: Any = None) -> RunRecordV2:
    """Infer and write the ``RunRecordV2`` (``origin="backfill"``) for one directory.

    Inputs: *source* (read-only build directory); *store* overrides
    ``store.store_root()``.

    Output: the record, also written atomically to
    ``store.backfill_dir(source, store)/manifest.inferred.json`` via
    ``record.write_manifest(..., filename=INFERRED_MANIFEST_FILENAME)``.
    ``run_id`` is ``store.backfill_id(source)`` (canonical path, so both case
    spellings of the checkout give one record).  Re-running overwrites the
    same record.

    ``run_status`` = ``manifest.summary_run_status(summary)`` for a
    ``runner_build``: ``failed`` when ``manifest.summary_failures`` finds an
    in-band failure (``pump_package``/``injector_package``/
    ``injector_throttle_map`` ``status == "failed"``, ``injector.rejected``,
    or ``injector.feasible``/``electric_pump.feasible`` false with no
    ``wall_geometry``: a gate exit); ``succeeded`` when ``wall_geometry`` is
    present (every 391385c success writes it); ``unknown`` otherwise
    (older-schema summaries, research-script summaries, an unreadable
    summary) and for every other kind.  So ``13kn_sl_full`` is ``failed``
    (``pump_package = {"status": "failed", "error": "KeyError: 'valid'"}``)
    and ``nozzle_run`` is ``failed`` (both gates infeasible, no
    ``wall_geometry``).  ``error`` joins the failure markers' messages.

    ``stages[]``: see :func:`_stages` (evidence = summary keys plus the
    stages of non-stale artifacts).  ``artifacts[]``: the classifier with
    ``produced_at_run=False``, then ``subassemblies.tag_members`` (a record's
    ``subassemblies`` names only the sub-assemblies it is a member of).
    ``subassemblies[]``: every built-in sub-assembly, resolved by
    :func:`_resolve_memberships` so that one sub-assembly never mixes design
    generations (``extra["subassembly_notes"]`` explains any that fell back
    to an earlier generation).  ``package_status`` is ``partial`` (a backfill
    claims nothing complete), ``events=None``, ``provenance=None``;
    ``label`` is the path relative to the nearest ``builds`` ancestor.

    ``extra``: ``source_path`` (canonical), ``backfill_kind``,
    ``backfill_limits`` (:data:`BACKFILL_LIMITS`), ``backfilled_at``,
    ``summary_present``, ``summary_mtime`` (when present),
    ``summary_unowned`` (raw unowned keys, non-finite floats as strings),
    ``stale_candidates`` and ``skipped`` (``{path, reason}`` entries the
    classifier did not record).  ``warnings`` name the stale-file count and
    an unreadable summary.

    Stale files: the runner reuses ``--out`` with ``mkdir(exist_ok=True)`` and
    never cleans it, so a build directory can mix several runs.
    ``13kn_sl_full`` does: ``wall.stl``, ``regen.stl`` and ``pintle/`` are from
    2026-07-03, ``summary.json`` and ``pump/`` from 2026-07-13 (the later run
    stopped at the pump package, before wall CAD).  Files whose mtime is more
    than :data:`STALE_THRESHOLD_S` older than ``summary.json`` are listed in
    ``extra["stale_candidates"]`` and still classified; the viewer must label
    them.  Service runs cannot mix, because every run has a fresh ``out/``.

    Side effects: writes only under the store.  Errors: ``FileNotFoundError``
    for a missing *source*, ``NotADirectoryError`` for a file; ``ValueError``
    if *source* is inside the store, or if the record directory would land
    inside *source* (a store inside the build tree), both compared as
    ``store.canonical_path``s.  Acceptance: ``builds/_archive_2026-11-05/tests/13kn_sl_full``
    gives 102 artifacts, 34 summary keys split over S02-S14, components
    nozzle/regen/injector/pump/pump.fuel/pump.ox/electrical.
    """

    given = Path(source)
    if not given.exists():
        raise FileNotFoundError(f"backfill source does not exist: {given}")
    if not given.is_dir():
        raise NotADirectoryError(f"backfill source is not a directory: {given}")
    source_path = canonical_path(given)
    root = store_root(store)
    target = backfill_dir(source_path, root)
    if _is_within(source_path, root):
        raise ValueError(f"refusing to backfill {source_path}: it is inside the store {root}")
    if _is_within(target, source_path):
        raise ValueError(
            f"refusing to backfill {source_path}: the record directory {target} would be inside it "
            "(backfill never writes into a build directory)"
        )

    kind = detect_kind(source_path)
    tree = classify_tree(source_path, produced_at_run=False)
    # Any kind keeps its summary's raw keys (a research scan's best/config);
    # only a runner build's summary says anything about stages or status.
    summary, warnings = _read_summary(source_path)
    run_status = summary_run_status(summary) if kind == "runner_build" else "unknown"
    failures = summary_failures(summary) if kind == "runner_build" else ()
    _fragments, unowned = summary_fragments(summary or {})

    extra: dict[str, Any] = {
        "source_path": str(source_path),
        "backfill_kind": kind,
        "backfill_limits": dict(BACKFILL_LIMITS),
        "backfilled_at": utc_now_iso(),
        "summary_present": summary is not None,
        "summary_unowned": _json_safe(unowned),
        "stale_candidates": [],
        "skipped": [entry.to_dict() for entry in tree.skipped],
    }
    fresh_stages: set[str] = set()
    summary_file = source_path / "summary.json"
    if summary_file.is_file():
        extra["summary_mtime"] = _iso_mtime(summary_file)
        reference = summary_file.stat().st_mtime
        for artifact in tree.artifacts:
            if reference - (source_path / artifact.path).stat().st_mtime > STALE_THRESHOLD_S:
                extra["stale_candidates"].append(artifact.path)
            elif artifact.stage is not None and summary is not None and kind == "runner_build":
                fresh_stages.add(artifact.stage)
        if extra["stale_candidates"]:
            warnings.append(
                f"{len(extra['stale_candidates'])} file(s) are more than "
                f"{STALE_THRESHOLD_S / 60:.0f} min older than summary.json and may be left "
                "over from an earlier run in the same --out (extra.stale_candidates)"
            )
    if tree.skipped:
        count = len(tree.skipped)
        warnings.append(f"{count} {'entry was' if count == 1 else 'entries were'} not "
                        "classified (extra.skipped)")

    stages = _stages(summary, run_status, fresh_stages) if kind == "runner_build" else ()
    memberships, notes = _resolve_memberships(source_path, tree.artifacts, summary,
                                              set(extra["stale_candidates"]), stages)
    if notes:
        extra["subassembly_notes"] = notes
        warnings.append(f"{len(notes)} sub-assembl{'y' if len(notes) == 1 else 'ies'} built from "
                        "files left over from an earlier run (extra.subassembly_notes)")
    artifacts = tag_members(tree.artifacts, memberships)

    record = RunRecordV2(
        run_id=backfill_id(source_path),
        job_kind="engine",
        run_status=run_status,
        origin="backfill",
        workflow=None,
        package_status="partial",
        error="; ".join(f.error for f in failures) or None,
        label=_label(source_path),
        stages=stages,
        artifacts=artifacts,
        subassemblies=memberships,
        provenance=None,
        events=None,
        warnings=tuple(warnings),
        extra=extra,
    )
    target.mkdir(parents=True, exist_ok=True)
    write_manifest(target, record, filename=INFERRED_MANIFEST_FILENAME)
    return record


def _backfill_many(sources: Iterable[Path], store: Any) -> tuple[list[RunRecordV2], list[tuple[Path, str]]]:
    records: list[RunRecordV2] = []
    failures: list[tuple[Path, str]] = []
    for source in sources:
        try:
            records.append(backfill_directory(Path(source), store=store))
        except (OSError, ValueError, ServiceError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"backfill failed for {source}: {message}", file=sys.stderr)
            failures.append((Path(source), message))
    return records, failures


def backfill(sources: Iterable[Path], *, store: Any = None) -> list[RunRecordV2]:
    """Backfill several directories; one failure does not stop the rest.

    Output: the records written, in input order.  A directory that fails
    (``OSError``/``ValueError``/``ServiceError``: missing, unreadable,
    inside the store) is
    reported on stderr and skipped (``main`` exits 1 if any failed).
    """

    return _backfill_many(sources, store)[0]


def _resolve_catalog_entry(entry: Mapping[str, Any], catalog_dir: Path,
                           repo: Path | None) -> Path | None:
    """First existing directory an entry's ``path`` can mean, or ``None``.

    Tried in order: inside the archive that holds the catalog (``builds/X``
    -> ``<catalog dir>/X``; another location such as ``scripts/builds/X`` ->
    ``<catalog dir>/scripts_builds/X``, which is how
    ``_archive_2026-11-05`` stores them); then ``<repo>/<path>`` (where the
    catalog was generated); then ``<catalog dir>/../<path>``.
    """

    path = entry.get("path")
    if not isinstance(path, str) or not path or path.startswith("/") or ".." in path.split("/"):
        return None
    location = entry.get("location")
    candidates: list[Path] = []
    if isinstance(location, str) and location and path.startswith(location.rstrip("/") + "/"):
        rest = path[len(location.rstrip("/")) + 1:]
        archive = catalog_dir if location.strip("/") == "builds" else catalog_dir / location.strip("/").replace("/", "_")
        candidates.append(archive / rest)
    if repo is not None:
        candidates.append(repo / path)
    candidates.append(catalog_dir.parent / path)
    return next((c for c in candidates if c.is_dir()), None)


def _expand_containers(directory: Path) -> list[Path]:
    """*directory*, or its sub-builds when it only groups them (``tests/``, ``samples/``).

    A directory with no regular files of its own (``.DS_Store`` aside) but
    with subdirectories is a container: each subdirectory is a build.
    Applied recursively; a container with nothing in it gives ``[]``.
    """

    try:
        children = sorted(directory.iterdir())
    except OSError:
        return [directory]
    files = [c for c in children if c.is_file() and c.name != ".DS_Store"]
    subdirs = [c for c in children if c.is_dir() and not c.is_symlink()]
    if files or not subdirs:
        return [directory] if files else []
    expanded: list[Path] = []
    for sub in subdirs:
        expanded.extend(_expand_containers(sub))
    return expanded


def seed_from_catalog(catalog_path: Path) -> list[Path]:
    """Source directories listed in a ``catalog.json`` (``builds/_archive_2026-11-05``).

    The catalog has ``entries[]`` with ``path`` (relative to the repository
    root, e.g. ``builds/13kn_engine``), ``location``, ``type``
    (``dir``/``file``) and ``file_count``.  Returns, in catalog order and
    without duplicates, the existing directories of ``dir`` entries with
    ``file_count > 0``, each resolved by :func:`_resolve_catalog_entry`
    (the archive first, because the catalog's ``builds/X`` entries were
    moved into it) and expanded by :func:`_expand_containers` (so
    ``builds/tests`` yields its six sub-builds).  Entries that resolve to
    nothing are skipped.  Read-only.  Errors: ``ValueError`` if the file is
    not a catalog (no ``entries`` list).
    """

    catalog_path = Path(catalog_path)
    doc = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping) or not isinstance(doc.get("entries"), list):
        raise ValueError(f"{catalog_path} is not a builds catalog (no 'entries' list)")
    catalog_dir = catalog_path.resolve().parent
    repo = Path(doc["repo"]) if isinstance(doc.get("repo"), str) and doc["repo"] else None
    seen: set[str] = set()
    sources: list[Path] = []
    for entry in doc["entries"]:
        if not isinstance(entry, Mapping) or entry.get("type") != "dir":
            continue
        count = entry.get("file_count")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            continue
        directory = _resolve_catalog_entry(entry, catalog_dir, repo)
        if directory is None:
            continue
        for build in _expand_containers(directory):
            key = str(canonical_path(build))
            if key not in seen:
                seen.add(key)
                sources.append(build)
    return sources


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lrekit service backfill",
        description="Infer run records for existing build directories (plan §6). "
                    "Writes <store>/backfill/<id>/manifest.inferred.json; never writes "
                    "into the build directories.",
    )
    parser.add_argument("directories", nargs="*", type=Path, metavar="DIR",
                        help="build directories to backfill")
    parser.add_argument("--store", type=Path, default=None,
                        help="app store root (default: $LREKIT_STORE, else "
                             "~/.local/share/lrekit/store)")
    parser.add_argument("--catalog", type=Path, default=None, metavar="FILE",
                        help="also backfill every directory listed in this catalog.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m lrekit.service.backfill [--store DIR] [--catalog FILE] DIR...``.

    Exit 0 when every directory was backfilled, 1 if any failed, 2 for usage
    errors (including no directory at all).  Prints one tab-separated line
    per record: run id, kind, run status, artifact count, source path.
    """

    parser = _parser()
    try:
        args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exc:  # argparse already printed the usage error
        return 2 if exc.code else 0
    sources = list(args.directories)
    if args.catalog is not None:
        try:
            sources.extend(seed_from_catalog(args.catalog))
        except (OSError, ValueError) as exc:
            print(f"cannot read catalog {args.catalog}: {exc}", file=sys.stderr)
            return 2
    if not sources:
        parser.print_usage(sys.stderr)
        print("lrekit service backfill: error: give at least one DIR or --catalog", file=sys.stderr)
        return 2
    records, failures = _backfill_many(sources, args.store)
    for record in records:
        print("\t".join((record.run_id, str(record.extra.get("backfill_kind")), record.run_status,
                         f"{len(record.artifacts)} artifacts", str(record.extra.get("source_path")))))
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
