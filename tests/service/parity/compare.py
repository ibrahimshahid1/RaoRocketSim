"""Parity comparison: a legacy-runner golden against a later run (JOB_SERVICE_PLAN §3).

The parity suite (plan §3 "Parity suite") pins what the unmodified legacy
runner produces at a baseline SHA (391385c, then the IBR-48 merge) and checks
that a job-service run of the same argfile produces the same thing.  This
module is the comparison half; ``make_goldens.py`` (same directory) produces
the goldens with the inventory helpers defined here, so both sides of a
comparison are measured by one piece of code.

Golden layout (``builds/_goldens/<sha>/<case>/``, gitignored)::

    golden.json     schema GOLDEN_SCHEMA: case, command, provenance, run
                    (exit code, wall time, peak RSS/footprint), outcome, inventory
    out/            the runner's --out directory, untouched
    log.txt         combined stdout+stderr in arrival order (what the worker's
                    log.txt holds)
    streams.jsonl   one ["stdout"|"stderr", line] per line, arrival order
                    (failure_message needs the stream of each line; order is
                    exact within a stream, best effort across the two pipes,
                    as in the worker's banner bridge)

Comparison rules (plan §3; any loosening needs a recorded reason, see
:data:`SUMMARY_TOLERANCE_OVERRIDES` and :data:`JSON_IGNORED_POINTERS`):

* outcome: success vs failure must match, and so must the stages walked
  (``stages_seen``: the banner walk; the service side reads it from
  ``outcome.json``; skipped with a note when either side lacks it).  Failure
  goldens must also match on the
  failed stage and the failure message (normalised: ANSI stripped, argparse
  ``<prog>: error:`` -> ``error:``, out-dir and repo-root paths tokenised,
  module qualification of an exception type dropped).  For a failure golden
  only the outcome gates; artifact and summary differences become notes.
* ``summary.json``: per owning stage (``manifest.SUMMARY_KEY_OWNERS``),
  strings and booleans exact, numerics ``rel 1e-9``, NaN equals NaN.
* artifacts: the ``(role, component, part_key, format)`` multiset.
* STEP: CadQuery import validity and volume at ``rel 1e-6`` (files carry
  timestamps, so bytes are not compared).
* PNG: dimensions and non-blank.
* CSV and JSON (other than ``summary.json``): exact, after path tokenising.
* Everything else (STL, GIF, SVG, TXT): multiset only; sha256 is recorded.

Paths embedded in outputs are tokenised before comparing strings: the runner
writes both the ``--out`` value as given (``pintle/injector_manufacturing_report.json``)
and its resolved absolute form (``summary.json`` ``injector_package``), and a
golden's out directory never equals a service run's ``<run_dir>/out``.

Heavy dependencies (CadQuery, Pillow) are imported lazily, only when a STEP
or PNG must be measured; identical bytes reuse the golden's measurements.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from lrekit.service.events import match_banner, match_error_hint, strip_ansi
from lrekit.service.legacy import failure_message, normalise_prog
from lrekit.service.manifest import CLASSIFIER_RULES, SUMMARY_KEY_OWNERS, summary_failures
from lrekit.service.stage_ids import INITIAL_STAGE, legacy_index

__all__ = [
    "ArtifactKey",
    "BASELINE_SHA",
    "DEFAULT_GOLDENS_ROOT",
    "Difference",
    "GOLDEN_FILENAME",
    "GOLDEN_SCHEMA",
    "INCOMPLETE_MARKER",
    "JSON_IGNORED_POINTERS",
    "PARITY_CASES",
    "ParityCase",
    "ParityReport",
    "REPO_ROOT",
    "STEP_VOLUME_REL_TOL",
    "SUMMARY_REL_TOL",
    "SUMMARY_TOLERANCE_OVERRIDES",
    "artifact_keys",
    "classify_path",
    "compare",
    "derive_outcome",
    "golden_dir",
    "inventory",
    "load_view",
    "normalise_message",
    "png_check",
    "step_check",
]

# --------------------------------------------------------------------------- #
# Constants                                                                     #
# --------------------------------------------------------------------------- #

GOLDEN_SCHEMA = "lrekit.parity_golden.v1"
GOLDEN_FILENAME = "golden.json"
#: Present while a golden is being written; a golden with it is ignored.
INCOMPLETE_MARKER = ".incomplete"
#: Baseline the M0 goldens are taken on (plan §3, §8 M0).
BASELINE_SHA = "391385c"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLDENS_ROOT = REPO_ROOT / "builds" / "_goldens"

SUMMARY_REL_TOL = 1e-9
STEP_VOLUME_REL_TOL = 1e-6
OUT_TOKEN = "<OUT>"
REPO_TOKEN = "<REPO>"

#: Per-key loosening of the summary rule: JSON-pointer prefix (``/cooling/q_max``)
#: -> ``(rel_tol, reason)``, ``rel_tol=None`` meaning "not compared".  Plan §3:
#: "Any per-key loosening needs a recorded reason".  Empty at 391385c: a
#: repeat run of the goldens matched exactly (see make_goldens ``verify``).
SUMMARY_TOLERANCE_OVERRIDES: dict[str, tuple[float | None, str]] = {}

#: Exact-JSON exemptions: out-relative path glob -> {JSON-pointer prefix: reason}.
#: Empty at 391385c for the same reason.
JSON_IGNORED_POINTERS: dict[str, dict[str, str]] = {}

#: Differences listed per check before the report truncates (the count is kept).
MAX_DIFFS_PER_CHECK = 40


@dataclass(frozen=True)
class ParityCase:
    """One reference argfile of plan §3 and what its 391385c golden is expected to be.

    ``expect`` is what the plan says happens at the baseline; the golden
    records what actually happened, and the parity test compares against
    the golden.  ``make_goldens`` warns when the two disagree.
    """

    name: str
    argfile: str
    expect: str
    note: str

    def __post_init__(self) -> None:
        if self.expect not in ("success", "failure"):
            raise ValueError(f"ParityCase.expect must be 'success' or 'failure': {self.expect!r}")


#: The four reference argfiles (plan §3).  Names are the argfile stems.
PARITY_CASES: tuple[ParityCase, ...] = (
    ParityCase("lox_rp1_13kn_copper_316l_full_engine",
               "examples/cli/lox_rp1_13kn_copper_316l_full_engine.args", "success",
               "main gate: regen wall, pintle STEP set, electric pump"),
    ParityCase("test_13kn_rao_bvp_flowfield",
               "examples/cli/test_13kn_rao_bvp_flowfield.args", "success",
               "contour stage: rao-bvp solve, flow field and construction diagrams"),
    ParityCase("test_13kn_movable_pintle",
               "examples/cli/test_13kn_movable_pintle.args", "failure",
               "failure parity: eps 4.524 is outside the SP-125 v2 chart domain (D-02, IBR-49)"),
    ParityCase("test_13kn_sealevel_regen_allstl",
               "examples/cli/test_13kn_sealevel_regen_allstl.args", "failure",
               "failure parity: D-02 first; then IBR-48 assembly interference and regen-brep memory"),
)
CASES_BY_NAME: dict[str, ParityCase] = {case.name: case for case in PARITY_CASES}


def golden_dir(name: str, *, sha: str = BASELINE_SHA, root: Path | None = None) -> Path:
    """``<root>/<sha>/<name>``; *root* defaults to ``$LREKIT_PARITY_GOLDENS`` or ``builds/_goldens``."""

    base = root if root is not None else Path(os.environ.get("LREKIT_PARITY_GOLDENS", DEFAULT_GOLDENS_ROOT))
    return Path(base) / sha / name


# --------------------------------------------------------------------------- #
# Artifact keys: (role, component, part_key, format)                           #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True, order=True)
class ArtifactKey:
    """The identity the artifact multiset compares (plan §3); paths are not part of it."""

    role: str
    component: str | None
    part_key: str | None
    format: str

    def as_tuple(self) -> tuple[str, str, str, str]:
        return (self.role, self.component or "-", self.part_key or "-", self.format)


def file_format(relpath: str) -> str:
    """Lower-cased final extension (``step`` for ``.stp``); ``""`` without one."""

    name = relpath.rsplit("/", 1)[-1]
    if "." not in name:
        return ""
    ext = name.rsplit(".", 1)[-1].lower()
    return "step" if ext == "stp" else ext


def classify_path(relpath: str) -> ArtifactKey:
    """First matching ``manifest.CLASSIFIER_RULES`` entry for one out-relative POSIX path.

    Mirrors the rule half of ``manifest.classify`` (first match wins,
    ``{stem}`` = file name up to its first ``.``).  The sibling demotion
    needs the whole file set; see :func:`artifact_keys`.
    """

    for rule in CLASSIFIER_RULES:
        if fnmatch.fnmatchcase(relpath, rule.pattern):
            stem = relpath.rsplit("/", 1)[-1].split(".", 1)[0]
            part_key = stem if rule.part_key == "{stem}" else rule.part_key
            return ArtifactKey(rule.role, rule.component, part_key, file_format(relpath))
    raise AssertionError("CLASSIFIER_RULES must end with a catch-all rule")  # pragma: no cover


def artifact_keys(relpaths: Iterable[str]) -> dict[str, ArtifactKey]:
    """Classify a whole file set: rule table, sibling demotion, sidecar components.

    Both set-level steps follow the ``manifest.classify`` specification:
    when a ``.step`` and a ``.stl`` share a stem in one directory, the STL is
    the tessellation of that B-rep and becomes ``mesh`` (part key kept); a
    ``<stem>.cad.json`` sidecar takes the component of its subject (the
    STEP, else the STL, with that stem in the same directory).
    """

    paths = sorted(set(relpaths))
    keys = {path: classify_path(path) for path in paths}
    step_stems = {path.rsplit(".", 1)[0] for path in paths if file_format(path) == "step"}
    for path, key in keys.items():
        if key.format == "stl" and key.role == "cad.part" and path.rsplit(".", 1)[0] in step_stems:
            keys[path] = ArtifactKey("mesh", key.component, key.part_key, key.format)
    for path, key in keys.items():
        if path.endswith(".cad.json") and key.component is None:
            base = path[: -len(".cad.json")]
            subject = next((keys[f"{base}.{ext}"] for ext in ("step", "stl") if f"{base}.{ext}" in keys), None)
            if subject is not None and subject.component is not None:
                keys[path] = ArtifactKey(key.role, subject.component, key.part_key, key.format)
    return keys


def _classifier_keys(out_dir: Path, relpaths: Sequence[str]) -> tuple[dict[str, ArtifactKey], str]:
    """Keys for a real directory: ``manifest.classify`` once it exists, else the mirror.

    Using the service's own classifier on the golden side, once implemented,
    keeps both sides of the multiset on one piece of logic.
    """

    try:
        from lrekit.service.manifest import classify

        records = classify(out_dir, produced_at_run=True)
    except NotImplementedError:
        return artifact_keys(relpaths), "rule-table mirror (manifest.classify is a stub)"
    keys = {rec.path: ArtifactKey(rec.role, rec.component, rec.part_key, rec.format) for rec in records}
    return keys, "manifest.classify"


# --------------------------------------------------------------------------- #
# Inventory                                                                     #
# --------------------------------------------------------------------------- #

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def list_files(out_dir: Path) -> list[str]:
    """Out-relative POSIX paths of every regular file (``.DS_Store`` skipped), sorted."""

    files = []
    for path in Path(out_dir).rglob("*"):
        if path.name == ".DS_Store" or path.is_symlink() or not path.is_file():
            continue
        files.append(path.relative_to(out_dir).as_posix())
    return sorted(files)


def step_check(path: Path) -> dict[str, Any]:
    """Import a STEP file with CadQuery and measure it.

    Returns ``valid`` (``Shape.isValid()`` of the compound of the imported
    roots, and at least one solid), ``n_solids``, ``n_faces``, ``volume``
    (sum of solid volumes in OCCT's import unit, mm^3) and ``bbox``; or
    ``valid=False`` with ``error`` when the import fails, ``valid=None``
    when CadQuery is unavailable (the comparison then fails: STEP parity
    cannot be claimed without measuring).
    """

    try:
        import cadquery as cq
    except Exception as exc:  # noqa: BLE001 - any import failure means "cannot measure"
        return {"valid": None, "error": f"cadquery unavailable: {type(exc).__name__}: {exc}"}
    try:
        shapes = [s for s in cq.importers.importStep(str(path)).vals() if isinstance(s, cq.Shape)]
        compound = cq.Compound.makeCompound(shapes)
        solids = compound.Solids()
        box = compound.BoundingBox()
        return {
            "valid": bool(compound.isValid()) and len(solids) > 0,
            "n_solids": len(solids),
            "n_faces": len(compound.Faces()),
            "volume": float(sum(solid.Volume() for solid in solids)),
            "volume_unit": "mm^3",
            "bbox": [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax],
        }
    except Exception as exc:  # noqa: BLE001 - a broken file is a measurement, not a crash
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def _png_size(path: Path) -> tuple[int, int] | None:
    with open(path, "rb") as handle:
        head = handle.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", head[16:24])


def png_check(path: Path) -> dict[str, Any]:
    """PNG ``width``/``height`` (from IHDR) and ``nonblank`` (more than one pixel value).

    ``nonblank`` uses Pillow's per-band extrema; ``None`` when Pillow is
    unavailable or the file cannot be decoded (``error`` says why).
    """

    size = _png_size(path)
    if size is None:
        return {"width": None, "height": None, "nonblank": None, "error": "not a PNG (bad signature/IHDR)"}
    result: dict[str, Any] = {"width": size[0], "height": size[1], "nonblank": None}
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.load()
            extrema = image.getextrema()
            result["mode"] = image.mode
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    bands = extrema if extrema and isinstance(extrema[0], tuple) else (extrema,)
    result["nonblank"] = any(low != high for low, high in bands)
    return result


def _text_rows(path: Path) -> int | None:
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            return sum(1 for _ in handle)
    except (OSError, UnicodeDecodeError):
        return None


def inventory(out_dir: Path, *, deep: bool = True,
              step_checker: Callable[[Path], dict[str, Any]] = step_check,
              png_checker: Callable[[Path], dict[str, Any]] = png_check,
              reuse: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One entry per file under *out_dir*: path, bytes, sha256, role hints, measurements.

    Role hints come from :func:`artifact_keys` (the rule-table mirror, so a
    golden records the same hints whether or not ``manifest.classify`` is
    implemented yet).  With *deep*, STEP files get :func:`step_check`, PNGs
    :func:`png_check`, JSON a ``parses`` flag and CSV a row count.  *reuse*
    maps path -> an earlier entry: when its sha256 equals this file's, its
    measurements are copied instead of re-measured (identical bytes,
    identical geometry).  Read-only.
    """

    out_dir = Path(out_dir)
    relpaths = list_files(out_dir)
    keys = artifact_keys(relpaths)
    entries = []
    for relpath in relpaths:
        path = out_dir / relpath
        key = keys[relpath]
        entry: dict[str, Any] = {
            "path": relpath,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "role": key.role,
            "component": key.component,
            "part_key": key.part_key,
            "format": key.format,
        }
        earlier = (reuse or {}).get(relpath)
        if deep:
            measured = key.format in ("step", "png")
            if measured and earlier and earlier.get("sha256") == entry["sha256"] and key.format in earlier:
                entry[key.format] = earlier[key.format]
            elif key.format == "step":
                entry["step"] = step_checker(path)
            elif key.format == "png":
                entry["png"] = png_checker(path)
            elif key.format == "json":
                try:
                    _load_json(path)
                    entry["json"] = {"parses": True}
                except (OSError, ValueError) as exc:
                    entry["json"] = {"parses": False, "error": f"{type(exc).__name__}: {exc}"}
            elif key.format == "csv":
                entry["csv"] = {"rows": _text_rows(path)}
        entries.append(entry)
    return entries


# --------------------------------------------------------------------------- #
# Outcome (failure parity)                                                      #
# --------------------------------------------------------------------------- #

_TRACEBACK_HEAD = "Traceback (most recent call last):"
#: ``lrekit.x.y.SomeError: msg`` -> ``SomeError: msg`` (a traceback prints the
#: qualified name of a non-builtin exception; the job host records
#: ``type(exc).__name__``).
_QUALIFIED_EXC_RE = re.compile(r"^(?:[A-Za-z_]\w*\.)+(?=[A-Za-z_]\w*: )")


def _escaped_exception(pairs: Sequence[tuple[str, str]], exit_code: int | None) -> str | None:
    """``"<Type>: <message>"`` of an uncaught exception, read from the stderr traceback."""

    if exit_code != 1:
        return None
    stderr = [line.rstrip("\n") for stream, line in pairs if stream == "stderr"]
    if not any(line.startswith(_TRACEBACK_HEAD) for line in stderr):
        return None
    for line in reversed(stderr):
        if line.strip():
            return line.strip()
    return None


def derive_outcome(pairs: Sequence[tuple[str, str]], *, exit_code: int | None,
                   summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """Classify one legacy run from its ``(stream, line)`` output, exit code and summary.

    Mirrors what the job service records for the same run, so a golden and
    a service run are judged by the same rules:

    * stages seen: the banner bridge's walk (``events.match_banner`` on both
      streams, starting in ``INITIAL_STAGE``, never moving backwards in
      ``LEGACY_STAGE_ORDER``);
    * hint stage: the last ``events.match_error_hint`` line;
    * markers: ``manifest.summary_failures(summary)``;
    * failed stage (``legacy.split_stages`` rule 3): hint, else the latest
      marker, else the last stage seen;
    * message: ``legacy.failure_message`` over the last 50 lines, with an
      exception read from a stderr traceback (exit status 1).

    ``kind`` is ``success`` for exit 0 without an escaped exception, else
    ``failure``.  Pure.
    """

    current = INITIAL_STAGE
    stages_seen = [INITIAL_STAGE]
    hint_stage = None
    hint_line = None
    for _stream, line in pairs:
        stage = match_banner(line)
        if stage is not None and legacy_index(stage) > legacy_index(current):
            current = stage
            stages_seen.append(stage)
        hint = match_error_hint(line)
        if hint is not None:
            hint_stage, hint_line = hint, strip_ansi(line).strip()
    exception = _escaped_exception(pairs, exit_code)
    markers = summary_failures(summary)
    marker_stages = [marker.stage for marker in markers]
    success = exit_code == 0 and exception is None
    if success:
        failed_stage = None
        message = None
        failed_stages = sorted(set(marker_stages), key=legacy_index)
    else:
        failed_stage = hint_stage or (marker_stages[-1] if marker_stages else None) or current
        message = failure_message(pairs[-50:], exit_code=exit_code, exception=exception)
        failed_stages = sorted({failed_stage, *marker_stages}, key=legacy_index)
    return {
        "kind": "success" if success else "failure",
        "exit_code": exit_code,
        "exception": exception,
        "stages_seen": stages_seen,
        "last_stage": current,
        "hint_stage": hint_stage,
        "hint_line": hint_line,
        "summary_markers": [{"stage": m.stage, "key": m.key, "error": m.error} for m in markers],
        "failed_stage": failed_stage,
        "failed_stages": failed_stages,
        "message": message,
    }


def normalise_message(message: str | None, tokens: Sequence[tuple[str, str]] = ()) -> str | None:
    """Failure message as compared: ANSI stripped, trimmed, ``error:`` prog, paths tokenised."""

    if message is None:
        return None
    text = normalise_prog(strip_ansi(message).strip())
    text = _QUALIFIED_EXC_RE.sub("", text)
    return _replace_tokens(text, tokens)


# --------------------------------------------------------------------------- #
# Views of the two sides                                                       #
# --------------------------------------------------------------------------- #

def _load_json(path: Path) -> Any:
    """``json.loads`` keeping NaN/Infinity (the runner writes them, e.g. atomization)."""

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _path_forms(path: str | os.PathLike[str] | None) -> list[str]:
    """The spellings of one directory a file may embed: as given, absolute, resolved."""

    if not path:
        return []
    text = str(path).rstrip("/")
    forms = {text, os.path.abspath(text), os.path.realpath(text)}
    return sorted((form for form in forms if form and form != "."), key=len, reverse=True)


def _tokens(out_forms: Iterable[str], repo_forms: Iterable[str]) -> list[tuple[str, str]]:
    """Replacement pairs, longest first; out-dir spellings before repo-root ones (out is inside it)."""

    pairs = [(form, OUT_TOKEN) for form in out_forms] + [(form, REPO_TOKEN) for form in repo_forms]
    seen: set[str] = set()
    unique = []
    for form, token in sorted(pairs, key=lambda item: (item[1] != OUT_TOKEN, -len(item[0]))):
        if form not in seen and len(form) > 1:
            seen.add(form)
            unique.append((form, token))
    return unique


def _replace_tokens(text: str, tokens: Sequence[tuple[str, str]]) -> str:
    for form, token in tokens:
        if form in text:
            text = text.replace(form, token)
    return text


@dataclass
class RunView:
    """One side of a comparison, whatever produced it.

    ``kind``: ``golden`` (a ``golden.json`` directory, e.g. a golden or a
    ``make_goldens one --root <elsewhere>`` repeat run), ``service`` (a
    ``<store>/runs/<run_id>`` directory with ``manifest.json``) or
    ``directory`` (a bare runner ``--out`` directory, or one holding
    ``out/``; no outcome is recorded, so the outcome check fails).
    """

    kind: str
    root: Path
    out_dir: Path
    outcome: dict[str, Any] | None
    tokens: list[tuple[str, str]]
    inventory: list[dict[str, Any]] | None = None
    artifact_keys: dict[str, ArtifactKey] | None = None
    doc: dict[str, Any] | None = None


def _service_outcome(root: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    outcome_doc: dict[str, Any] = {}
    if (root / "outcome.json").is_file():
        try:
            outcome_doc = _load_json(root / "outcome.json")
        except (OSError, ValueError):
            outcome_doc = {}
    run_status = manifest.get("run_status")
    kind = {"succeeded": "success", "failed": "failure"}.get(str(run_status), str(run_status))
    stages = [s for s in manifest.get("stages") or () if isinstance(s, Mapping)]
    failed = [s for s in stages if s.get("status") == "failed"]
    run_error = manifest.get("error") or outcome_doc.get("error")
    chosen: Mapping[str, Any] | None = None
    if len(failed) == 1:
        chosen = failed[0]
    elif failed:
        by_error = [s for s in failed if run_error and s.get("error") == run_error]
        by_attribution = [s for s in failed if s.get("id") == outcome_doc.get("failed_stage")]
        chosen = (by_error or by_attribution or failed[-1:])[0]
    message = (chosen or {}).get("error") or run_error
    return {
        "kind": kind,
        "exit_code": outcome_doc.get("exit_code", manifest.get("exit_code")),
        "failed_stage": (chosen or {}).get("id") if kind != "success" else None,
        "failed_stages": [s.get("id") for s in failed],
        "message": message if kind != "success" else None,
        "run_status": run_status,
        "stages_seen": (list(outcome_doc["stages_seen"])
                        if isinstance(outcome_doc.get("stages_seen"), list) else None),
    }


def load_view(path: str | os.PathLike[str], *, extra_repo_roots: Iterable[str] = ()) -> RunView:
    """Read one side of a comparison (see :class:`RunView` for the accepted layouts)."""

    root = Path(path)
    repo_forms = [*_path_forms(REPO_ROOT), *(f for r in extra_repo_roots for f in _path_forms(r))]
    golden_json = root / GOLDEN_FILENAME
    if golden_json.is_file():
        doc = _load_json(golden_json)
        if doc.get("schema") != GOLDEN_SCHEMA:
            raise ValueError(f"{golden_json}: schema {doc.get('schema')!r} is not {GOLDEN_SCHEMA!r}")
        out_forms = [form for given in (doc.get("out_dir") or {}).values() for form in _path_forms(given)]
        out_forms += _path_forms(root / "out")
        repo_forms += _path_forms(doc.get("repo_root"))
        return RunView("golden", root, root / "out", doc.get("outcome"),
                       _tokens(out_forms, repo_forms), inventory=doc.get("inventory"), doc=doc)
    manifest_json = root / "manifest.json"
    if manifest_json.is_file():
        manifest = _load_json(manifest_json)
        out_dir = root / "out"
        keys = None
        records = manifest.get("artifacts") or []
        if records:
            keys = {r["path"]: ArtifactKey(r["role"], r.get("component"), r.get("part_key"), r["format"])
                    for r in records}
        return RunView("service", root, out_dir, _service_outcome(root, manifest),
                       _tokens(_path_forms(out_dir), repo_forms), artifact_keys=keys, doc=manifest)
    out_dir = root / "out" if (root / "out").is_dir() else root
    if not out_dir.is_dir():
        raise FileNotFoundError(f"{root}: not a golden, a service run directory or an output directory")
    return RunView("directory", root, out_dir, None, _tokens(_path_forms(out_dir), repo_forms))


# --------------------------------------------------------------------------- #
# Value comparison                                                             #
# --------------------------------------------------------------------------- #

def _pointer_escape(key: Any) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


def _override_for(pointer: str, overrides: Mapping[str, tuple[float | None, str]]) -> tuple[bool, float | None]:
    """(matched, rel_tol) of the longest override prefix covering *pointer*."""

    best = None
    for prefix in overrides:
        if pointer == prefix or pointer.startswith(prefix.rstrip("/") + "/"):
            if best is None or len(prefix) > len(best):
                best = prefix
    if best is None:
        return False, None
    return True, overrides[best][0]


def _numbers_equal(a: float, b: float, rel_tol: float | None) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    if rel_tol is None:
        return a == b
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def diff_values(golden: Any, actual: Any, *, pointer: str = "", rel_tol: float | None,
                tokens_golden: Sequence[tuple[str, str]] = (),
                tokens_actual: Sequence[tuple[str, str]] = (),
                overrides: Mapping[str, tuple[float | None, str]] | None = None,
                out: list[tuple[str, Any, Any]] | None = None) -> list[tuple[str, Any, Any]]:
    """Structural JSON diff -> ``[(pointer, golden, actual), ...]``.

    Strings are compared after path tokenising (each side with its own
    tokens), booleans and ``None`` exactly, numbers with *rel_tol* (``None``
    = exact; NaN equals NaN; an int and a float compare by value), dict keys
    as sets, lists element-wise.  *overrides* loosen or skip sub-trees by
    pointer prefix.
    """

    out = [] if out is None else out
    overrides = overrides or {}
    matched, override_tol = _override_for(pointer, overrides) if overrides else (False, None)
    if matched and override_tol is None:
        return out
    tol = override_tol if matched else rel_tol
    if isinstance(golden, Mapping) and isinstance(actual, Mapping):
        for key in golden:
            child = f"{pointer}/{_pointer_escape(key)}"
            if key not in actual:
                out.append((child, golden[key], "<missing>"))
            else:
                diff_values(golden[key], actual[key], pointer=child, rel_tol=rel_tol,
                            tokens_golden=tokens_golden, tokens_actual=tokens_actual,
                            overrides=overrides, out=out)
        for key in actual:
            if key not in golden:
                out.append((f"{pointer}/{_pointer_escape(key)}", "<missing>", actual[key]))
        return out
    if isinstance(golden, list) and isinstance(actual, list):
        if len(golden) != len(actual):
            out.append((f"{pointer}#len", len(golden), len(actual)))
        for index, (left, right) in enumerate(zip(golden, actual)):
            diff_values(left, right, pointer=f"{pointer}/{index}", rel_tol=rel_tol,
                        tokens_golden=tokens_golden, tokens_actual=tokens_actual,
                        overrides=overrides, out=out)
        return out
    if _is_number(golden) and _is_number(actual):
        if not _numbers_equal(float(golden), float(actual), tol):
            out.append((pointer, golden, actual))
        return out
    if isinstance(golden, str) and isinstance(actual, str):
        if _replace_tokens(golden, tokens_golden) != _replace_tokens(actual, tokens_actual):
            out.append((pointer, golden, actual))
        return out
    if type(golden) is not type(actual) or golden != actual:
        out.append((pointer, golden, actual))
    return out


# --------------------------------------------------------------------------- #
# Report                                                                        #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Difference:
    """One parity difference.  ``check`` is outcome/summary/artifacts/step/png/csv/json."""

    check: str
    key: str
    golden: Any = None
    actual: Any = None
    detail: str = ""

    def __str__(self) -> str:
        text = f"[{self.check}] {self.key}: golden={_short(self.golden)} actual={_short(self.actual)}"
        return f"{text} ({self.detail})" if self.detail else text


def _short(value: Any, limit: int = 160) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class ParityReport:
    """Result of :func:`compare`.

    ``differences`` gate (``ok`` is ``not differences``); ``notes`` do not
    (for a failure golden, artifact and summary differences are notes; also
    informational facts such as which classifier was used).  ``checked``
    counts what was compared, so an empty comparison cannot pass silently.
    """

    golden: str
    run: str
    golden_kind: str
    run_kind: str
    differences: list[Difference] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checked: dict[str, int] = field(default_factory=dict)
    truncated: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.differences

    def to_dict(self) -> dict[str, Any]:
        return {
            "golden": self.golden, "run": self.run, "golden_kind": self.golden_kind,
            "run_kind": self.run_kind, "ok": self.ok,
            "differences": [d.__dict__ for d in self.differences],
            "notes": list(self.notes), "checked": dict(self.checked), "truncated": dict(self.truncated),
        }

    def format(self) -> str:
        head = "PARITY OK" if self.ok else f"PARITY FAILED ({len(self.differences)} differences)"
        lines = [f"{head}: golden={self.golden} run={self.run} ({self.run_kind})",
                 "checked: " + ", ".join(f"{k}={v}" for k, v in sorted(self.checked.items()))]
        lines += [f"  {d}" for d in self.differences]
        lines += [f"  ... {n} more {check} differences" for check, n in sorted(self.truncated.items())]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


class _Collector:
    """Gathers differences per check, demoting them to notes when the check does not gate."""

    def __init__(self, report: ParityReport, *, gating: Callable[[str], bool]) -> None:
        self.report = report
        self.gating = gating
        self.counts: Counter[str] = Counter()

    def add(self, diff: Difference) -> None:
        self.counts[diff.check] += 1
        if self.counts[diff.check] > MAX_DIFFS_PER_CHECK:
            self.report.truncated[diff.check] = self.counts[diff.check] - MAX_DIFFS_PER_CHECK
            return
        if self.gating(diff.check):
            self.report.differences.append(diff)
        else:
            self.report.notes.append(f"non-gating: {diff}")


# --------------------------------------------------------------------------- #
# compare()                                                                     #
# --------------------------------------------------------------------------- #

def _compare_outcome(golden: RunView, run: RunView, add: Callable[[Difference], None],
                     report: ParityReport) -> None:
    g, r = golden.outcome, run.outcome
    if g is None:
        add(Difference("outcome", "golden", None, None, "golden records no outcome"))
        return
    if r is None:
        add(Difference("outcome", "kind", g.get("kind"), None,
                       f"{run.kind} side records no outcome (no golden.json or manifest.json)"))
        return
    report.checked["outcome"] = 1
    if g.get("kind") != r.get("kind"):
        add(Difference("outcome", "kind", g.get("kind"), r.get("kind"),
                       f"run_status={r.get('run_status')!r}" if "run_status" in r else ""))
        return
    g_seen, r_seen = g.get("stages_seen"), r.get("stages_seen")
    if isinstance(g_seen, list) and isinstance(r_seen, list):
        if g_seen != r_seen:
            add(Difference("outcome", "stages_seen", g_seen, r_seen,
                           "the runner walked different stages (banner walk)"))
    else:
        report.notes.append("stages_seen not compared: "
                            + ("golden" if not isinstance(g_seen, list) else run.kind)
                            + " side records none")
    if g.get("kind") != "failure":
        return
    if g.get("failed_stage") != r.get("failed_stage"):
        add(Difference("outcome", "failed_stage", g.get("failed_stage"), r.get("failed_stage")))
    g_msg = normalise_message(g.get("message"), golden.tokens)
    r_msg = normalise_message(r.get("message"), run.tokens)
    if g_msg != r_msg:
        add(Difference("outcome", "message", g_msg, r_msg))
    if sorted(g.get("failed_stages") or []) != sorted(r.get("failed_stages") or []):
        report.notes.append(f"failed stage sets differ: golden={g.get('failed_stages')} "
                            f"run={r.get('failed_stages')}")


def _compare_summary(golden: RunView, run: RunView, add: Callable[[Difference], None],
                     report: ParityReport, overrides: Mapping[str, tuple[float | None, str]]) -> None:
    g_path, r_path = golden.out_dir / "summary.json", run.out_dir / "summary.json"
    if not g_path.is_file() and not r_path.is_file():
        report.notes.append("no summary.json on either side")
        return
    if not g_path.is_file() or not r_path.is_file():
        add(Difference("summary", "summary.json", g_path.is_file(), r_path.is_file(), "present?"))
        return
    try:
        g_sum, r_sum = _load_json(g_path), _load_json(r_path)
    except (OSError, ValueError) as exc:
        add(Difference("summary", "summary.json", None, None, f"unreadable: {exc}"))
        return
    report.checked["summary_keys"] = len(g_sum)
    for key in list(g_sum) + [k for k in r_sum if k not in g_sum]:
        stage = SUMMARY_KEY_OWNERS.get(key, "unowned")
        if key not in r_sum or key not in g_sum:
            add(Difference("summary", f"{stage}:/{key}", "<present>" if key in g_sum else "<missing>",
                           "<present>" if key in r_sum else "<missing>", "key"))
            continue
        for pointer, left, right in diff_values(
                g_sum[key], r_sum[key], pointer=f"/{_pointer_escape(key)}", rel_tol=SUMMARY_REL_TOL,
                tokens_golden=golden.tokens, tokens_actual=run.tokens, overrides=overrides):
            add(Difference("summary", f"{stage}:{pointer}", left, right))


def _pair_files(g_keys: Mapping[str, ArtifactKey], r_keys: Mapping[str, ArtifactKey]) -> list[tuple[str, str]]:
    """Pair golden and run files: same path first, then by key when a key group is one-to-one."""

    pairs = [(path, path) for path in g_keys if path in r_keys and g_keys[path] == r_keys[path]]
    taken_g = {g for g, _ in pairs}
    taken_r = {r for _, r in pairs}
    left: dict[ArtifactKey, list[str]] = {}
    right: dict[ArtifactKey, list[str]] = {}
    for path, key in g_keys.items():
        if path not in taken_g:
            left.setdefault(key, []).append(path)
    for path, key in r_keys.items():
        if path not in taken_r:
            right.setdefault(key, []).append(path)
    for key, g_paths in left.items():
        r_paths = right.get(key, [])
        if len(g_paths) == len(r_paths):
            pairs.extend(zip(sorted(g_paths), sorted(r_paths)))
    return sorted(pairs)


def _compare_artifacts(golden: RunView, run: RunView, add: Callable[[Difference], None],
                       report: ParityReport) -> list[tuple[str, str]]:
    g_files = list_files(golden.out_dir) if golden.out_dir.is_dir() else []
    r_files = list_files(run.out_dir) if run.out_dir.is_dir() else []
    g_keys, g_source = _classifier_keys(golden.out_dir, g_files) if g_files else ({}, "none")
    if run.artifact_keys is not None:
        r_keys, r_source = dict(run.artifact_keys), "service manifest artifacts[]"
    else:
        r_keys, r_source = _classifier_keys(run.out_dir, r_files) if r_files else ({}, "none")
    report.notes.append(f"artifact keys: golden from {g_source}; run from {r_source}")
    report.checked["artifacts"] = len(g_keys)
    g_count = Counter(k.as_tuple() for k in g_keys.values())
    r_count = Counter(k.as_tuple() for k in r_keys.values())
    for key in sorted(set(g_count) | set(r_count)):
        if g_count[key] != r_count[key]:
            g_paths = sorted(p for p, k in g_keys.items() if k.as_tuple() == key)
            r_paths = sorted(p for p, k in r_keys.items() if k.as_tuple() == key)
            add(Difference("artifacts", "(" + ", ".join(key) + ")", g_count[key], r_count[key],
                           f"golden={g_paths[:4]} run={r_paths[:4]}"))
    moved = sorted(set(g_keys) ^ set(r_keys))
    if moved and g_count == r_count:
        report.notes.append(f"{len(moved)} paths differ but the key multiset matches: {moved[:6]}")
    return _pair_files(g_keys, r_keys)


def _golden_entries(golden: RunView) -> dict[str, Mapping[str, Any]]:
    return {entry["path"]: entry for entry in golden.inventory or ()}


def _measure(view: RunView, relpath: str, fmt: str, cache: Mapping[str, Mapping[str, Any]],
             step_checker: Callable[[Path], dict[str, Any]],
             png_checker: Callable[[Path], dict[str, Any]],
             reuse: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Measurement of one file: recorded (sha256-verified) when possible, else measured now."""

    path = view.out_dir / relpath
    sha = sha256_file(path)
    for candidate in (cache.get(relpath), reuse):
        if candidate and candidate.get("sha256") == sha and fmt in candidate:
            return dict(candidate[fmt])
    return step_checker(path) if fmt == "step" else png_checker(path)


def _compare_step(rel_g: str, rel_r: str, g: Mapping[str, Any], r: Mapping[str, Any],
                  add: Callable[[Difference], None]) -> None:
    key = rel_g if rel_g == rel_r else f"{rel_g} ~ {rel_r}"
    if g.get("valid") is None or r.get("valid") is None:
        add(Difference("step", key, g.get("valid"), r.get("valid"),
                       "not measured: " + str(g.get("error") or r.get("error"))))
        return
    if g.get("valid") != r.get("valid"):
        add(Difference("step", key + "#valid", g.get("valid"), r.get("valid"), str(r.get("error") or "")))
        return
    gv, rv = g.get("volume"), r.get("volume")
    if gv is not None or rv is not None:
        if gv is None or rv is None or not _numbers_equal(float(gv), float(rv), STEP_VOLUME_REL_TOL):
            add(Difference("step", key + "#volume", gv, rv, f"rel_tol={STEP_VOLUME_REL_TOL}"))


def _compare_png(key: str, g: Mapping[str, Any], r: Mapping[str, Any],
                 add: Callable[[Difference], None]) -> None:
    if (g.get("width"), g.get("height")) != (r.get("width"), r.get("height")):
        add(Difference("png", key + "#size", (g.get("width"), g.get("height")),
                       (r.get("width"), r.get("height"))))
    if r.get("nonblank") is not True or g.get("nonblank") != r.get("nonblank"):
        add(Difference("png", key + "#nonblank", g.get("nonblank"), r.get("nonblank"),
                       str(r.get("error") or g.get("error") or "")))


def _compare_text(golden: RunView, run: RunView, rel_g: str, rel_r: str,
                  add: Callable[[Difference], None]) -> None:
    g_path, r_path = golden.out_dir / rel_g, run.out_dir / rel_r
    if sha256_file(g_path) == sha256_file(r_path):
        return
    key = rel_g if rel_g == rel_r else f"{rel_g} ~ {rel_r}"
    try:
        g_text = _replace_tokens(g_path.read_text(encoding="utf-8"), golden.tokens)
        r_text = _replace_tokens(r_path.read_text(encoding="utf-8"), run.tokens)
    except UnicodeDecodeError as exc:
        add(Difference("csv", key, None, None, f"not UTF-8 text: {exc}"))
        return
    if g_text == r_text:
        return
    g_lines, r_lines = g_text.splitlines(), r_text.splitlines()
    for number, (left, right) in enumerate(zip(g_lines, r_lines), start=1):
        if left != right:
            add(Difference("csv", f"{key}:{number}", left, right))
            return
    add(Difference("csv", f"{key}#lines", len(g_lines), len(r_lines)))


def _compare_json_file(golden: RunView, run: RunView, rel_g: str, rel_r: str,
                       add: Callable[[Difference], None]) -> None:
    g_path, r_path = golden.out_dir / rel_g, run.out_dir / rel_r
    if sha256_file(g_path) == sha256_file(r_path):
        return
    key = rel_g if rel_g == rel_r else f"{rel_g} ~ {rel_r}"
    try:
        g_doc, r_doc = _load_json(g_path), _load_json(r_path)
    except (OSError, ValueError) as exc:
        add(Difference("json", key, None, None, f"unreadable: {exc}"))
        return
    ignored: dict[str, tuple[float | None, str]] = {}
    for pattern, pointers in JSON_IGNORED_POINTERS.items():
        if fnmatch.fnmatchcase(rel_g, pattern):
            ignored.update({pointer: (None, reason) for pointer, reason in pointers.items()})
    for pointer, left, right in diff_values(g_doc, r_doc, rel_tol=None, tokens_golden=golden.tokens,
                                            tokens_actual=run.tokens, overrides=ignored):
        add(Difference("json", f"{key}:{pointer or '/'}", left, right))


def compare(golden_dir: str | os.PathLike[str], run_dir: str | os.PathLike[str], *,
            step_checker: Callable[[Path], dict[str, Any]] = step_check,
            png_checker: Callable[[Path], dict[str, Any]] = png_check,
            summary_overrides: Mapping[str, tuple[float | None, str]] | None = None) -> ParityReport:
    """Compare a golden with a run directory under the plan §3 rules (module docstring).

    *golden_dir* must hold ``golden.json``; *run_dir* may be another golden
    (a repeat run), a service run directory (``manifest.json`` + ``out/``)
    or a bare output directory.  Golden-side STEP/PNG measurements are read
    from ``golden.json`` (verified by sha256); run-side ones are measured
    unless the bytes are identical to the golden's.  Never writes.
    """

    golden = load_view(golden_dir)
    if golden.kind != "golden":
        raise ValueError(f"{golden_dir}: not a golden (no {GOLDEN_FILENAME})")
    extra_roots = [golden.doc.get("repo_root")] if golden.doc and golden.doc.get("repo_root") else []
    run = load_view(run_dir, extra_repo_roots=extra_roots)
    report = ParityReport(str(golden_dir), str(run_dir), golden.kind, run.kind)
    failure_golden = (golden.outcome or {}).get("kind") == "failure"
    collector = _Collector(report, gating=lambda check: check == "outcome" or not failure_golden)
    add = collector.add

    _compare_outcome(golden, run, add, report)
    overrides = dict(SUMMARY_TOLERANCE_OVERRIDES)
    overrides.update(summary_overrides or {})
    _compare_summary(golden, run, add, report, overrides)
    pairs = _compare_artifacts(golden, run, add, report)

    g_cache = _golden_entries(golden)
    r_cache = _golden_entries(run) if run.kind == "golden" else {}
    for rel_g, rel_r in pairs:
        fmt = file_format(rel_g)
        if rel_g == "summary.json":
            continue
        if fmt in ("step", "png"):
            g_meas = _measure(golden, rel_g, fmt, g_cache, step_checker, png_checker)
            r_meas = _measure(run, rel_r, fmt, r_cache, step_checker, png_checker,
                              reuse=g_cache.get(rel_g))
            report.checked[fmt] = report.checked.get(fmt, 0) + 1
            if fmt == "step":
                _compare_step(rel_g, rel_r, g_meas, r_meas, add)
            else:
                _compare_png(rel_g if rel_g == rel_r else f"{rel_g} ~ {rel_r}", g_meas, r_meas, add)
        elif fmt == "csv":
            report.checked["csv"] = report.checked.get("csv", 0) + 1
            _compare_text(golden, run, rel_g, rel_r, add)
        elif fmt == "json":
            report.checked["json"] = report.checked.get("json", 0) + 1
            _compare_json_file(golden, run, rel_g, rel_r, add)
    if failure_golden:
        report.notes.append("failure golden: only the outcome gates (plan §3 failure parity)")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m tests.service.parity.compare GOLDEN RUN [--json]`` -> exit 0 on parity."""

    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("golden")
    parser.add_argument("run")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = compare(args.golden, args.run)
    print(json.dumps(report.to_dict(), indent=2, default=repr) if args.json else report.format())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
