"""Legacy adapter: run the unmodified flag runner inside the worker (plan §3 Step 1).

A ``design_package`` job carried as ``legacy_argv`` runs
``lrekit.application.runner.main(argv + ["--out", "<run_dir>/out"])`` in the
worker's *job host* process.  Zero runner edits: everything the service learns
comes from the runner's return value, its stdout/stderr (via
``events.BannerBridge``), ``out/summary.json`` and the files in ``out/``.

Runner facts at 391385c this adapter depends on (``application/runner.py``):

* ``main(argv: list[str] | None = None) -> int`` takes argv without the
  program name (``None`` means ``sys.argv[1:]``).  It returns ``0`` on
  success and ``2`` on handled failures; ``argparse.error`` raises
  ``SystemExit(2)``; CAD/assembly gates raise ``RuntimeError`` (6976);
  anything else propagates as an exception.
* Every handled ``return 2`` prints its reason to **stdout** through
  ``red()`` just before returning (4120, 4128, 4846, 4902, 4909, 5204, 5245,
  5662, 5696, 6214, 6343, 6378, 6387, 6527, 6574, 6800, 6822, 6883).
  ``red()`` emits ANSI only when stdout is a TTY and ``NO_COLOR`` is unset
  (``_COLOR``, line 81), so in the job host a red line cannot be told from
  any other line; :func:`failure_message` uses text patterns instead.
* argparse's ``prog`` is ``basename(sys.argv[0])``; ``_want_windows`` (312)
  reads ``sys.argv[1:]`` when it is not given argv, and treats an *empty*
  one as an interactive run.  :func:`run_legacy` therefore sets
  ``sys.argv = [LEGACY_PROG, *argv]`` for the call (the whole argv, not just
  the name) and restores it after.
* ``@path`` tokens are expanded by ``_expand_arg_files`` before parsing:
  top-level paths resolve against the process cwd, nested ones against the
  including file; ``#`` comments and blank lines are ignored; POSIX
  ``shlex`` quoting; recursion is an error.  The job host's cwd is the run
  directory, so the service expands argfiles at submission
  (:func:`expand_argfiles`) and stores only expanded tokens.
* Path-valued flags (:data:`LEGACY_PATH_FLAGS`) are opened relative to the
  cwd, which in the job host is the run directory; files are therefore
  staged into ``<run_dir>/inputs/`` at submission (:func:`stage_inputs`).
* The ``ArgumentParser`` (2838) keeps argparse's default ``allow_abbrev``,
  so a unique prefix such as ``--interact`` selects ``--interactive``;
  :func:`refused_tokens` refuses prefixes of refused flags too.
* ``--out`` defaults to the cwd-relative ``builds/nozzle_run`` and is
  created with ``mkdir(parents=True, exist_ok=True)`` at 4361, *after*
  thermochemistry; argparse keeps the last ``--out``, so appending one
  overrides the argfile's (unless a ``--`` token precedes it, which is why
  ``--`` is refused).
* ``summary.json`` is written on several early-exit paths too (6217, 6348,
  6381, 6389, 6532, 6579), so its presence does not mean success; the exit
  status decides.  The final write is at 6982, before the "▸ Done" panel.
* A bare argv (no tokens) or ``-i`` opens the interactive menu and calls
  ``input()``; the job host's stdin is ``/dev/null`` and ``validate``
  refuses both.
* ``--engine-mdo``/``--engine-mdo-optimize``/``--requirements`` dispatch to
  entirely different pipelines before the design path (3836-3854);
  ``--isp-sweep`` and ``--mdo-station-study`` only act inside them.  None of
  them is a ``design_package``; they are refused (``analyze``/``optimize``
  jobs, M2+).
* ``REPO_ROOT = repository_root()`` is evaluated at import from the
  package's ``__file__`` (falls back to cwd only outside a checkout) and is
  used for ``audit_model_registry``; ``LREKIT_REPO_ROOT`` is not read by
  ``lrekit.paths`` today.
* Matplotlib: ``_ensure_pyplot(show)`` selects Agg when ``show`` is False,
  and ``show`` needs a TTY, so a job host without a TTY always renders to files.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from lrekit.service import events as _events
from lrekit.service._io import (
    check_choice,
    check_document,
    check_finite,
    dataclass_to_dict,
    sha256_bytes,
    sha256_file,
)
from lrekit.service.backends.base import ResourceRequest
from lrekit.service.cancel import CANCEL_TRIGGERS, CancelledError
from lrekit.service.events import ANSI_RE, match_banner, match_error_hint
from lrekit.service.manifest import summary_evidence, summary_failures, summary_fragments
from lrekit.service.record import ArgfileRef, InputRef, StageRecord
from lrekit.service.stage_ids import (
    INITIAL_STAGE,
    LEGACY_ALWAYS_RUN,
    LEGACY_RUNNER_STAGES,
    STAGE_IDS,
    check_stage_id,
    legacy_index,
)
from lrekit.service.store import INPUTS_DIRNAME

__all__ = [
    "ARGPARSE_PROG_RE",
    "FAILURE_MESSAGE_PATTERNS",
    "LEGACY_ALTERNATE_MODE_FLAGS",
    "LEGACY_PATH_FLAGS",
    "LEGACY_PROG",
    "LEGACY_REFUSED_FLAGS",
    "LEGACY_REFUSED_TOKENS",
    "LEGACY_RESEARCH_FLAGS",
    "LEGACY_RESOURCE_FLAGS",
    "LEGACY_RESOURCE_FLAG_SHADOWS",
    "LegacyOutcome",
    "estimate_resources",
    "expand_argfiles",
    "failure_message",
    "normalise_prog",
    "read_summary",
    "refused_tokens",
    "run_legacy",
    "split_stages",
    "stage_corrections",
    "stage_inputs",
    "synthesise_outcome",
    "unrequested_cancel_error",
]

#: ``sys.argv[0]`` while the runner runs in the job host: the console-script
#: name (``[project.scripts] lrekit``), so argparse errors read
#: ``lrekit: error: ...`` as they do for a user, not ``worker.py: error:``.
LEGACY_PROG = "lrekit"

#: argparse's ``<prog>: error: `` prefix.  Goldens produced with ``python -m
#: lrekit`` say ``__main__.py: error:``; failure-parity comparisons apply
#: :func:`normalise_prog` to both sides.
ARGPARSE_PROG_RE = re.compile(r"^[^\s:]+: error: ", re.M)

#: Flags that open other pipelines than the design path (see module docstring).
LEGACY_ALTERNATE_MODE_FLAGS: tuple[str, ...] = (
    "--engine-mdo", "--engine-mdo-optimize", "--requirements", "--isp-sweep",
    "--mdo-station-study",
)

#: Flags a ``design_package`` job may not carry: they prompt, need a TTY, exit
#: before producing anything, or leave the design path.
LEGACY_REFUSED_FLAGS: tuple[str, ...] = (
    "-i", "--interactive", "--show", "-h", "--help", "--tags", "--list-materials",
    *LEGACY_ALTERNATE_MODE_FLAGS,
)

#: Exact tokens refused anywhere: ``--`` ends option parsing, so the appended
#: ``--out <run_dir>/out`` would become a positional argument.
LEGACY_REFUSED_TOKENS: tuple[str, ...] = ("--",)

#: The seven advanced overrides of plan §2.  Allowed, but they stamp the run
#: ``applicability="research"``.
LEGACY_RESEARCH_FLAGS: tuple[str, ...] = (
    "--allow-chart-extrapolation", "--allow-throat-radius-extension",
    "--allow-unconverged", "--allow-infeasible-injector", "--allow-infeasible-pump",
    "--allow-open-pump-mesh", "--allow-incomplete-physics",
)

#: Path-valued runner flags at 391385c (``type=Path``) -> literal values that
#: are not paths.  ``--out`` is not listed: the service always overrides it.
#: Not paths, despite their names: ``--radiation-bands-json`` (inline JSON,
#: ``json.loads`` at 4027) and ``--movable-cd-map`` (inline ``F:CD,...``
#: pairs, ``_parse_opening_cd_map``).  ``--mdo-chamber-property-table`` is
#: read only by the MDO/requirements paths, but staging it is harmless.
LEGACY_PATH_FLAGS: dict[str, tuple[str, ...]] = {
    "--frozen-gas-table": (),
    "--release-evidence-manifest": (),
    "--mdo-chamber-property-table": ("catalog",),
}

#: Ordered patterns for the failure message of a handled failure, matched with
#: ``re.search`` on ANSI-stripped stdout *and* stderr lines; the last
#: matching line of the tail wins (it is the one nearest the exit).
FAILURE_MESSAGE_PATTERNS: tuple[str, ...] = (
    r"contour failed the export gate",
    r"thrust-chamber geometry gates failed",
    r"chamber geometry rejected: ",
    r"injector rejected: ",
    r"gates FAILED",
    r"requested .* failed a required",
    r"requested throttle map is not reachable",
    r"CAD export failed: ",
    r"no channel geometry fits the throat",
    r"needs --material",
    r"needs real propellant identities",
    r"^[^\s:]+: error: ",
)
_FAILURE_RES = tuple(re.compile(p) for p in FAILURE_MESSAGE_PATTERNS)

#: Exit statuses the runner uses on purpose; anything else is unexpected.
RUNNER_EXIT_OK = 0
RUNNER_EXIT_HANDLED_FAILURE = 2


def normalise_prog(text: str) -> str:
    """Replace argparse's ``<prog>: error: `` prefix with ``error: `` on every line."""

    return ARGPARSE_PROG_RE.sub("error: ", text)


def refused_tokens(argv: Sequence[str]) -> list[str]:
    """Tokens of *argv* that a ``design_package`` job may not carry, in order.

    A token is refused when it is in :data:`LEGACY_REFUSED_TOKENS`, when its
    option part (before ``=``) equals a :data:`LEGACY_REFUSED_FLAGS` entry or
    is a proper prefix of a long one (argparse ``allow_abbrev``; at least one
    character after ``--``), or when it is a short-option cluster (``-ih``)
    containing a refused short flag.  Values that follow a flag are checked
    too, which is conservative: a value that looks like a refused option
    would be parsed as one by argparse anyway.  A static test checks that no
    accepted runner flag is a proper prefix of a refused one, so this never
    refuses an exact, legitimate flag.  Pure.
    """

    long_refused = [f for f in LEGACY_REFUSED_FLAGS if f.startswith("--")]
    short_refused = {f[1] for f in LEGACY_REFUSED_FLAGS if re.fullmatch(r"-[A-Za-z]", f)}
    out: list[str] = []
    for token in argv:
        if token in LEGACY_REFUSED_TOKENS:
            out.append(token)
            continue
        option = token.split("=", 1)[0]
        if option.startswith("--") and len(option) > 2:
            if any(flag == option or flag.startswith(option) for flag in long_refused):
                out.append(token)
        elif re.fullmatch(r"-[A-Za-z]+", option):
            if set(option[1:]) & short_refused:
                out.append(token)
    return out


def failure_message(tail: Sequence[tuple[str, str]], *, exit_code: int | None,
                    exception: str | None) -> str:
    """The ``error`` text of a failed legacy run; never empty.

    *tail* is the bridge's combined tail: ``(stream, line)`` pairs from
    stdout and stderr in arrival order.  Precedence:

    1. an escaped exception: ``"<Type>: <message>"`` as given;
    2. the last tail line matching :data:`FAILURE_MESSAGE_PATTERNS`;
    3. for a handled failure (exit 2): the last non-empty stdout line that is
       not a banner (every ``return 2`` prints its reason last);
    4. the last non-empty stderr line;
    5. ``"runner exited with status <exit_code>"``.

    Lines are ANSI-stripped and whitespace-trimmed.  Pure.
    """

    if exception:
        return exception
    lines = [(stream, ANSI_RE.sub("", line).strip()) for stream, line in tail]
    lines = [(stream, line) for stream, line in lines if line]
    for _stream, line in reversed(lines):
        if any(pattern.search(line) for pattern in _FAILURE_RES):
            return line
    if exit_code == RUNNER_EXIT_HANDLED_FAILURE:
        for stream, line in reversed(lines):
            if stream == "stdout" and match_banner(line) is None and not line.startswith("▸"):
                return line
    for stream, line in reversed(lines):
        if stream == "stderr":
            return line
    return f"runner exited with status {exit_code}"


@dataclass(frozen=True)
class LegacyOutcome:
    """What one legacy runner invocation did, as observed by the job host.

    The job host writes it to ``<run_dir>/outcome.json``; the supervisor
    reads it to finalise the run, or synthesises one (``exit_code=None``,
    ``exception="job host killed by signal 9"`` ...) when the job host died
    before writing it.

    * ``exit_code`` -- ``main``'s return value or the ``SystemExit`` code;
      ``None`` when an exception escaped, a cancel interrupted the call, or
      the job host died.
    * ``exception`` -- ``"<Type>: <message>"`` of an escaped exception.
    * ``cancelled`` / ``cancel_trigger`` -- a :class:`~lrekit.service.cancel.CancelledError`
      interrupted the runner, and how it arrived (``cancel_file``,
      ``sigterm``, ``sigint``).
    * ``summary_present`` -- ``out/summary.json`` exists and parses.
    * ``stages_seen`` -- stages entered according to the banner bridge, in order.
    * ``last_stage`` -- the last of those (``None`` before any).
    * ``hint_stage`` -- the stage named by the last ``events.ERROR_STAGE_HINTS``
      match, else ``None``.
    * ``failed_stage`` -- the job host's attribution: ``hint_stage``, else
      ``last_stage``; ``None`` on success.  ``split_stages`` may refine it
      from summary markers when no hint matched.
    * ``error`` -- :func:`failure_message`; required whenever the outcome is
      neither a success nor a cancel.
    * ``duration_s`` -- wall time of the ``main`` call.
    """

    exit_code: int | None
    duration_s: float
    summary_present: bool
    exception: str | None = None
    cancelled: bool = False
    cancel_trigger: str | None = None
    stages_seen: tuple[str, ...] = ()
    last_stage: str | None = None
    hint_stage: str | None = None
    failed_stage: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.exit_code is not None and (isinstance(self.exit_code, bool)
                                           or not isinstance(self.exit_code, int)):
            raise ValueError("LegacyOutcome.exit_code must be an int or None")
        duration = check_finite(self.duration_s, "LegacyOutcome.duration_s", allow_none=False)
        if duration < 0.0:
            raise ValueError("LegacyOutcome.duration_s must be non-negative")
        object.__setattr__(self, "duration_s", duration)
        for name in ("summary_present", "cancelled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"LegacyOutcome.{name} must be a bool")
        if self.cancel_trigger is not None:
            check_choice(self.cancel_trigger, CANCEL_TRIGGERS, "LegacyOutcome.cancel_trigger")
        if self.cancelled != (self.cancel_trigger is not None):
            raise ValueError("LegacyOutcome.cancel_trigger is set exactly when cancelled is True")
        seen = tuple(self.stages_seen)
        for stage in seen:
            check_stage_id(stage, known_only=True)
        object.__setattr__(self, "stages_seen", seen)
        for name in ("last_stage", "hint_stage", "failed_stage"):
            value = getattr(self, name)
            if value is not None:
                check_stage_id(value, known_only=True)
        for name in ("exception", "error"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"LegacyOutcome.{name} must be a non-empty string or None")
        if self.exit_code is None and self.exception is None and not self.cancelled:
            raise ValueError("an outcome without an exit code must record an exception or a cancel")
        if self.succeeded and self.failed_stage is not None:
            raise ValueError("a successful outcome cannot name a failed stage")
        if not self.succeeded and not self.cancelled and self.error is None:
            raise ValueError("a failed outcome must carry an error (legacy.failure_message)")

    @property
    def succeeded(self) -> bool:
        """True for exit status 0 with no exception and no cancel."""

        return self.exit_code == RUNNER_EXIT_OK and self.exception is None and not self.cancelled

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> LegacyOutcome:
        data = check_document(cls, doc)
        data["stages_seen"] = tuple(data.get("stages_seen", ()))
        return cls(**data)


def expand_argfiles(argv: Sequence[str], *, cwd: Path) -> tuple[list[str], list[Any]]:
    """Expand ``@argfile`` tokens exactly as ``runner._expand_arg_files`` does.

    Mirrored (not imported) because importing the runner imports JAX and the
    API calls this at submission.  Differences from the runner, both
    deliberate: top-level relative paths resolve against the explicit *cwd*
    (not the process cwd), and each file read is returned as a
    ``record.ArgfileRef`` (given token, resolved path, sha256 of its bytes).

    Output: ``(expanded_tokens, argfile_refs)`` in expansion order.  Errors:
    ``ValueError`` with the runner's messages ("could not read argument file
    @<path>: ...", "could not parse argument file @<path>:<line>: ...",
    "recursive argument file include: @<path>").  A parity test compares the
    output with ``runner._expand_arg_files`` on the four argfiles.

    This is the only place ``@`` paths are resolved.  ``JobDocument`` refuses
    an unexpanded ``@`` token, so the job host (cwd = run directory) never
    has to resolve one against ``LREKIT_REPO_ROOT`` or anything else.
    """

    base = Path(os.path.abspath(cwd))
    refs: list[ArgfileRef] = []
    tokens = _expand_argfiles(list(argv), base_dir=None, cwd=base, seen=frozenset(), refs=refs)
    return tokens, refs


def _expand_argfiles(argv: list[str], *, base_dir: Path | None, cwd: Path,
                     seen: frozenset[Path], refs: list[ArgfileRef]) -> list[str]:
    """Recursive core of :func:`expand_argfiles` (same rules as the runner's)."""

    expanded: list[str] = []
    for arg in argv:
        if not (arg.startswith("@") and len(arg) > 1):
            expanded.append(arg)
            continue
        path = Path(arg[1:])
        if not path.is_absolute():
            path = (base_dir if base_dir is not None else cwd) / path
        path = path.resolve()
        if path in seen:
            raise ValueError(f"recursive argument file include: @{path}")
        try:
            data = path.read_bytes()
            text = data.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"could not read argument file @{path}: {exc}") from exc
        refs.append(ArgfileRef(given=arg[1:], resolved=str(path), sha256=sha256_bytes(data)))
        file_args: list[str] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            try:
                file_args.extend(shlex.split(line, comments=True, posix=True))
            except ValueError as exc:
                raise ValueError(f"could not parse argument file @{path}:{lineno}: {exc}") from exc
        expanded.extend(_expand_argfiles(file_args, base_dir=path.parent, cwd=cwd,
                                         seen=seen | frozenset({path}), refs=refs))
    return expanded


#: Characters kept in a staged input's file name; anything else becomes ``_``
#: so the run-relative path always passes ``manifest.check_relative_path``.
_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")


def stage_inputs(argv: Sequence[str], *, cwd: Path, run_dir: Path) -> tuple[list[str], list[Any]]:
    """Copy the files named by path-valued flags into ``<run_dir>/inputs/``.

    For every :data:`LEGACY_PATH_FLAGS` occurrence (``--flag value`` or
    ``--flag=value``) whose value is not one of the flag's literals: resolve
    the value against *cwd* (absolute values as given), require a regular
    file (``ValueError`` naming the flag otherwise; directories are refused
    in M1), copy it to ``inputs/<sha256[:12]>-<basename>`` (created on first
    use), and rewrite the token to that **run-relative** path, which the job
    host (cwd = run directory) resolves on any machine that mounts the run
    directory (Slurm over NFS, M5).  Abbreviated flags are not recognised
    here; ``api.validate`` refuses a token that is a proper prefix of a path
    flag so nothing escapes staging.

    Output: ``(rewritten_argv, input_refs)`` with one ``record.InputRef`` per
    staged occurrence.  Side effects: creates ``inputs/`` and copies files.
    Called by ``api.submit`` after the run directory exists and before
    ``job.json`` is written, so ``job.json`` is the staged form and the run
    directory is self-contained.

    The file is copied first and hashed from the copy, so the recorded
    ``sha256`` is always that of the bytes the run will read, even if the
    source changes during submission.  A value that starts with ``-`` is
    left alone (argparse would take it for an option and report the missing
    value itself); so is a flag with no value at the end of the argv.
    """

    tokens = list(argv)
    base = Path(os.path.abspath(cwd))
    root = Path(run_dir)
    refs: list[InputRef] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        flag, sep, inline = token.partition("=")
        if not token.startswith("--") or flag not in LEGACY_PATH_FLAGS:
            index += 1
            continue
        if sep:
            value_index, value = index, inline
        elif index + 1 < len(tokens):
            value_index, value = index + 1, tokens[index + 1]
        else:
            break
        if value in LEGACY_PATH_FLAGS[flag] or (not sep and value.startswith("-")):
            index = value_index + 1
            continue
        source = Path(os.path.abspath(value if os.path.isabs(value) else base / value))
        if not source.is_file():
            raise ValueError(f"{flag}: {value!r} is not a regular file (resolved to {source})")
        rel, digest = _stage_one(source, root)
        refs.append(InputRef(flag=flag, given=value, source=str(source), path=rel, sha256=digest))
        tokens[value_index] = f"{flag}={rel}" if sep else rel
        index = value_index + 1
    return tokens, refs


def _stage_one(source: Path, run_dir: Path) -> tuple[str, str]:
    """Copy *source* into ``<run_dir>/inputs/``; return ``(run-relative path, sha256)``."""

    inputs = run_dir / INPUTS_DIRNAME
    inputs.mkdir(exist_ok=True)
    staging = inputs / f".staging-{uuid.uuid4().hex[:12]}"
    try:
        shutil.copyfile(source, staging)
        digest, _size = sha256_file(staging)
        name = _UNSAFE_NAME_RE.sub("_", source.name) or "input"
        rel = f"{INPUTS_DIRNAME}/{digest[:12]}-{name}"
        os.replace(staging, run_dir / rel)
    finally:
        if staging.exists():
            staging.unlink()
    return rel, digest


#: Runner flags :func:`estimate_resources` reads.  argparse keeps
#: ``allow_abbrev``, so ``--regen-b`` *is* ``--regen-brep`` to the runner;
#: the estimate (enforced by the supervisor, and used for admission) must see
#: the same flag, or a 12 GB job is admitted and killed at 2 GB.
LEGACY_RESOURCE_FLAGS: tuple[str, ...] = (
    "--regen-brep", "--engine-assembly", "--complete-package", "--electric-pump",
    "--no-electric-pump", "--pump-cad", "--injector", "--injector-cad", "--cad",
    "--contour-method",
)

#: Exact runner flags that are also prefixes of a :data:`LEGACY_RESOURCE_FLAGS`
#: flag (argparse matches an exact flag before abbreviations, so they are
#: never expanded).  A static test keeps this equal to the runner's parser.
LEGACY_RESOURCE_FLAG_SHADOWS: frozenset[str] = frozenset({"--regen"})


def _canonical_resource_tokens(argv: Sequence[str]) -> list[str]:
    """*argv* with abbreviations of :data:`LEGACY_RESOURCE_FLAGS` written in full.

    An option token (``--x`` or ``--x=v``) that is not itself a resource flag
    or a shadowing runner flag, and is a prefix of exactly one resource flag,
    is replaced by that flag.  A prefix of several (``--c``) is left alone:
    argparse rejects it as ambiguous, so the run fails at S02 whatever its
    estimate.  Values are never touched (a value is never an option token
    because argparse would not accept it as one either).
    """

    out: list[str] = []
    for token in argv:
        option, eq, value = token.partition("=")
        if (option.startswith("--") and len(option) > 2 and option not in LEGACY_RESOURCE_FLAGS
                and option not in LEGACY_RESOURCE_FLAG_SHADOWS):
            matches = [flag for flag in LEGACY_RESOURCE_FLAGS if flag.startswith(option)]
            if len(matches) == 1:
                token = matches[0] + eq + value
        out.append(token)
    return out


def _option_values(argv: Sequence[str], flag: str) -> list[str | None]:
    """Values given to *flag* in *argv* (``--flag v`` or ``--flag=v``), in order."""

    values: list[str | None] = []
    for index, token in enumerate(argv):
        if token == flag:
            values.append(argv[index + 1] if index + 1 < len(argv) else None)
        elif token.startswith(flag + "="):
            values.append(token[len(flag) + 1:])
    return values


def _last_value(argv: Sequence[str], flag: str, default: str | None = None) -> str | None:
    """argparse semantics: the last occurrence of *flag* wins."""

    values = _option_values(argv, flag)
    return values[-1] if values else default


def _switch(argv: Sequence[str], flag: str) -> bool:
    """State of a store_true / ``BooleanOptionalAction`` flag (last of ``--x``/``--no-x``)."""

    state = False
    negative = "--no-" + flag[2:]
    for token in argv:
        if token == flag:
            state = True
        elif token == negative:
            state = False
    return state


def estimate_resources(argv: Sequence[str]) -> Any:
    """Resource estimate (``ResourceRequest``) for a legacy argv (plan §4 defaults).

    Token heuristics from the plan §0 costs: ``--regen-brep`` -> mem 12 GB
    (OOMs above 7 GB on the Mac); ``--engine-assembly``/``--pump-cad`` or
    ``--complete-package`` (full engine, ~4 min) -> 6 GB; ``--contour-method
    rao-bvp`` (~40 s, 1 GB) -> 3 GB; otherwise 2 GB.  cpus=1; walltime
    3600 s, or 1800 s without CAD flags.  Pure function.  These numbers are
    *enforced* by the worker's supervisor (memory footprint and walltime), so
    an estimate that is too low fails the run with "memory limit X GB
    exceeded in <stage>" rather than letting it grow unchecked.

    Because the estimate is enforced, the "full engine" and "CAD" tests
    follow the runner's *defaults*, not just the tokens present (argparse
    semantics: the last occurrence of a flag wins):

    * ``--pump-cad`` defaults to ``auto``, so ``--electric-pump`` alone
      exports pump CAD (the full-engine parity argfile passes no
      ``--pump-cad`` and would otherwise be estimated at 2 GB and killed);
    * ``--injector-cad`` defaults to ``auto`` (machined STEP when CadQuery
      is present), so ``--injector pintle`` is CAD work too;
    * ``--cad step|ipt|both`` exports solid CAD.

    Tiers: ``--regen-brep`` -> 12 GB; ``--engine-assembly``,
    ``--complete-package``, ``--electric-pump`` with pump CAD, or any other
    CAD export -> 6 GB; ``--contour-method rao-bvp`` -> 3 GB; else 2 GB.
    Walltime 3600 s with any CAD export, else 1800 s.  ``cpus=1``.

    Abbreviated flags count as the flag the runner's argparse expands them
    to (:func:`_canonical_resource_tokens`): ``--regen-b`` is ``--regen-brep``.
    """

    tokens = _canonical_resource_tokens(argv)
    regen_brep = "--regen-brep" in tokens
    pump_cad = _last_value(tokens, "--pump-cad", "auto") != "none"
    full_engine = ("--engine-assembly" in tokens or "--complete-package" in tokens
                   or (_switch(tokens, "--electric-pump") and pump_cad))
    pintle_cad = (_last_value(tokens, "--injector", "none") == "pintle"
                  and _last_value(tokens, "--injector-cad", "auto") != "none")
    any_cad = (regen_brep or full_engine or pintle_cad
               or _last_value(tokens, "--cad", "none") != "none")
    if regen_brep:
        mem_gb = 12.0
    elif any_cad:
        mem_gb = 6.0
    elif _last_value(tokens, "--contour-method") == "rao-bvp":
        mem_gb = 3.0
    else:
        mem_gb = 2.0
    return ResourceRequest(cpus=1, mem_gb=mem_gb, walltime_s=3600 if any_cad else 1800)


def run_legacy(job: Any, paths: Any, *, sink: Any, cancel: Any,
               runner_main: Callable[[list[str]], Any] | None = None) -> LegacyOutcome:
    """Run one ``legacy_argv`` job inside the job host; return the observed outcome.

    Inputs: ``job`` (``record.JobDocument`` with ``legacy_argv``, already
    staged), ``paths`` (``store.RunPaths``), ``sink`` (``events.EventSink``),
    ``cancel`` (``cancel.CancelToken``).

    Steps:

    1. attach a ``BannerBridge(sink, paths.log, cancel=cancel)`` (stdout,
       stderr and fds 1/2 -> ``log.txt`` + events; ``cancel.check`` at each
       stage boundary; heartbeat while attached);
    2. ``sys.stdin = open(os.devnull)``; ``sys.argv = [LEGACY_PROG, *argv]``
       where ``argv = list(job.legacy_argv) + ["--out", str(paths.out)]``;
    3. import the runner *inside* this function;
    4. ``with cancel.arm(current_stage=lambda: bridge.current_stage,
       on_request=<emit cancel_requested>):`` call ``runner.main(argv)``;
       catch ``SystemExit`` (take its code; ``None`` -> 0, a string -> 2),
       :class:`~lrekit.service.cancel.CancelledError` (-> ``cancelled=True``,
       ``cancel_trigger``), and ``Exception`` (-> ``exception``, traceback to
       ``log.txt``).  The ``with`` exits (handlers disarmed) before step 5.
       The watcher can race the end of the body (the signal lands after
       ``main`` returned but before ``arm`` disarmed), so the whole ``with``
       sits in an outer ``try/except CancelledError``: if ``main`` had
       already returned (or raised ``SystemExit``), that result stands -- a
       run that finished is not cancelled, and the supervisor's "success
       wins" rule ignores the late request; otherwise ``cancelled=True``;
    5. restore ``sys.argv``/``sys.stdin``; detach the bridge in ``finally``;
    6. build the outcome: ``stages_seen``/``last_stage``/``hint_stage`` from
       the bridge, ``failed_stage = hint_stage or last_stage`` unless
       successful, ``error = failure_message(bridge.tail_lines, ...)`` unless
       successful or cancelled.

    Side effects: the runner writes ``paths.out``; the bridge writes
    ``log.txt`` and ``events.jsonl``.  Never raises for a runner failure or
    a cancel.  The job host writes the returned outcome to ``outcome.json``;
    the supervisor classifies ``out/``, splits stages and writes the final
    manifest.

    *runner_main* replaces ``runner.main`` (tests only; the default imports
    the real runner inside the call, never at module import).  A
    ``SystemExit`` whose code is a string is printed to stderr first, as
    Python would have done, so the failure message can quote it.  A
    traceback is formatted inside the ``except`` but printed only after the
    cancel handlers are disarmed, so a late cancel cannot cut it short.  A
    ``cancel_requested`` event is emitted for a signal-triggered cancel
    (the watcher thread emits it for a ``CANCEL``-file cancel, through
    ``on_request``).
    """

    if job.legacy_argv is None:
        raise ValueError("run_legacy needs a JobDocument with legacy_argv")
    argv = [*job.legacy_argv, "--out", str(paths.out)]
    # cancel=: the bridge calls cancel.check(stage) at every stage boundary, so
    # a soft cancel stops at the next banner even when no signal is involved;
    # its own heartbeat thread runs while attached (the job host starts none).
    bridge = _events.BannerBridge(sink, paths.log, cancel=cancel)
    emitted_request: list[str] = []

    def on_request(request: Any, trigger: str) -> None:
        emitted_request.append(trigger)
        sink.emit("cancel_requested", stage=bridge.current_stage,
                  payload={"hard": request.hard, "reason": request.reason, "trigger": trigger})

    saved_argv, saved_stdin = sys.argv, sys.stdin
    result: tuple[str, Any] | None = None     # ("exit", code) or ("exception", text)
    cancel_exc: CancelledError | None = None
    tb_text: str | None = None
    started = time.monotonic()
    bridge.attach()
    try:
        devnull = open(os.devnull, encoding="utf-8")
        try:
            sys.stdin = devnull
            sys.argv = [LEGACY_PROG, *argv]
            try:
                main = runner_main if runner_main is not None else _import_runner_main()
                with cancel.arm(current_stage=lambda: bridge.current_stage, on_request=on_request):
                    try:
                        result = ("exit", main(argv))
                    except SystemExit as exc:
                        result = ("system_exit", exc.code)
                    except Exception as exc:
                        result = ("exception", f"{type(exc).__name__}: {exc}")
                        tb_text = traceback.format_exc()
            except CancelledError as exc:
                if result is None:
                    cancel_exc = exc
            except Exception as exc:
                # the runner import (or arm itself) failed before main ran
                if result is None:
                    result = ("exception", f"{type(exc).__name__}: {exc}")
                    tb_text = traceback.format_exc()
            finally:
                # idempotent; a SIGUSR1 landing at the first bytecode of the
                # context's __exit__ escapes the ``with`` before it disarmed
                _disarm(cancel)
            exit_code: int | None = None
            exception: str | None = None
            if cancel_exc is None and result is not None:
                kind, value = result
                if kind == "exception":
                    exception = value
                else:
                    exit_code = _exit_status(value, from_system_exit=(kind == "system_exit"))
            if tb_text:
                sys.stderr.write(tb_text)
                sys.stderr.flush()
            if cancel_exc is not None and not emitted_request:
                # a signal, or a stage-boundary check that beat the watcher thread
                request = _read_request(cancel) if cancel_exc.trigger == "cancel_file" else None
                sink.emit("cancel_requested", stage=bridge.current_stage, payload={
                    "hard": request.hard if request is not None else cancel_exc.trigger == "sigterm",
                    "reason": request.reason if request is not None else cancel_exc.reason,
                    "trigger": cancel_exc.trigger})
        finally:
            sys.argv, sys.stdin = saved_argv, saved_stdin
            devnull.close()
    finally:
        bridge.detach()

    duration = time.monotonic() - started
    seen = tuple(s for s in bridge.stages_seen if s in STAGE_IDS)
    last_stage = seen[-1] if seen else None
    hint = bridge.failure_hint[0] if bridge.failure_hint else None
    cancelled = cancel_exc is not None
    succeeded = (not cancelled and exception is None and exit_code == RUNNER_EXIT_OK)
    if succeeded:
        failed_stage = error = None
    elif cancelled:
        failed_stage, error = last_stage, None
    else:
        failed_stage = hint or last_stage
        error = failure_message(list(bridge.tail_lines), exit_code=exit_code, exception=exception)
    return LegacyOutcome(
        exit_code=None if cancelled else exit_code,
        duration_s=duration,
        summary_present=read_summary(paths.out) is not None,
        exception=None if cancelled else exception,
        cancelled=cancelled,
        cancel_trigger=cancel_exc.trigger if cancel_exc is not None else None,
        stages_seen=seen,
        last_stage=last_stage,
        hint_stage=hint,
        failed_stage=failed_stage,
        error=error,
    )


def _disarm(cancel: Any) -> None:
    """``cancel.disarm()`` when the token has it (it is idempotent)."""

    disarm = getattr(cancel, "disarm", None)
    if disarm is not None:
        disarm()


def _read_request(cancel: Any) -> Any:
    """``cancel.read()`` when the token has it and the file parses, else ``None``."""

    read = getattr(cancel, "read", None)
    if read is None:
        return None
    try:
        return read()
    except (OSError, ValueError):
        return None


def _import_runner_main() -> Callable[[list[str]], int]:
    """Import the flag runner (JAX, Matplotlib, CadQuery...) and return ``main``."""

    from lrekit.application import runner

    return runner.main


def _exit_status(value: Any, *, from_system_exit: bool) -> int:
    """Normalise ``main``'s return value or a ``SystemExit`` code to an int.

    ``None`` -> 0 and an int is kept (``bool`` as ``int``), like Python's own
    exit handling.  A ``SystemExit`` carrying anything else (a message) is a
    handled failure, 2 (the contract), and the message is printed to stderr
    as the interpreter would have.  A non-int return from ``main`` is 1.
    """

    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if from_system_exit:
        print(value, file=sys.stderr, flush=True)
        return RUNNER_EXIT_HANDLED_FAILURE
    return 1


def read_summary(out_dir: Path) -> dict[str, Any] | None:
    """``<out_dir>/summary.json`` as a dict, or ``None`` if absent, unreadable or not an object."""

    try:
        doc = json.loads((Path(out_dir) / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def unrequested_cancel_error(trigger: str | None) -> str:
    """Error of a run stopped by a signal that no ``CANCEL`` request explains."""

    if trigger == "sigterm":
        return "terminated by SIGTERM; no cancel was requested through the service"
    if trigger == "sigint":
        return "interrupted by SIGINT; no cancel was requested through the service"
    return "cancelled without a readable cancel request"


def synthesise_outcome(events: Sequence[Any], *, returncode: int | None, duration_s: float,
                       summary_present: bool, cancel: Any = None,
                       start_error: str | None = None) -> LegacyOutcome:
    """The outcome of a job host that exited without writing ``outcome.json``.

    Used by the supervisor (and by ``api.status`` for a lost worker whose job
    host left no outcome).  Inputs: the run's events, the job host's
    ``returncode`` (``Popen.returncode``: negative = killed by that signal;
    ``None`` when it never started or its status is unknown), the elapsed
    time, whether ``out/summary.json`` parses, the ``CancelRequest`` if any,
    and *start_error* when the job host could not be started at all.

    ``stages_seen``/``last_stage`` come from ``stage_started`` events,
    ``hint_stage`` from the last ``log`` line matching
    ``events.ERROR_STAGE_HINTS``.  ``exception`` names what happened ("job
    host killed by signal 9 (SIGKILL)", "job host exited with status 1
    without an outcome"); ``error`` is the cancel request's detail when it
    has one, else "job host killed by SIGKILL (likely out of memory) in
    <stage>", else the exception plus the stage.  ``exit_code`` is ``None``
    and ``cancelled`` is ``False``: :func:`split_stages` applies its cancel
    rule to a synthesised outcome when a request exists.  Pure.
    """

    seen: list[str] = []
    hint: str | None = None
    for event in events:
        if event.type == "stage_started" and event.stage in STAGE_IDS and event.stage not in seen:
            seen.append(event.stage)
        elif event.type == "log":
            stage = match_error_hint(str(event.payload.get("line", "")))
            if stage is not None:
                hint = stage
    last_stage = seen[-1] if seen else None
    where = f" in {last_stage}" if last_stage else " before the first stage"
    if start_error:
        exception = start_error
    elif returncode is not None and returncode < 0:
        exception = f"job host killed by signal {-returncode} ({_signal_name(-returncode)})"
    else:
        exception = f"job host exited with status {returncode} without an outcome"
    if cancel is not None and getattr(cancel, "detail", None):
        error = cancel.detail
    elif returncode == -signal.SIGKILL:
        error = f"job host killed by SIGKILL (likely out of memory){where}"
    else:
        error = exception + where
    return LegacyOutcome(
        exit_code=None, duration_s=max(0.0, float(duration_s)), summary_present=summary_present,
        exception=exception, stages_seen=tuple(seen), last_stage=last_stage, hint_stage=hint,
        failed_stage=hint or last_stage, error=error,
    )


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def split_stages(summary: Mapping[str, Any] | None, outcome: LegacyOutcome, *,
                 events: Sequence[Any] = (), cancel: Any = None,
                 ended_at: str | None = None) -> tuple[StageRecord, ...]:
    """Derive ``manifest.stages[]`` (``record.StageRecord``, ``source="legacy_split"``).

    Inputs: the parsed ``out/summary.json`` (or ``None``), the outcome, the
    run's events (for timestamps and to know what the bridge already
    reported), and the ``cancel.CancelRequest`` if one exists.  Pure.

    Definitions, over ``stage_ids.LEGACY_RUNNER_STAGES`` in order:

    * **evidence** of a stage: it was seen by the bridge
      (``outcome.stages_seen``), or ``manifest.summary_evidence(summary)``
      lists a key for it (a key proves its *first writer* block ran, so the
      ``spray_cstar_coupling`` stub and S14's early keys prove S05, not S08 or
      S14), or it is ``S14.summary`` and the outcome succeeded;
    * **implied**: an ``stage_ids.LEGACY_ALWAYS_RUN`` stage positioned before
      the latest stage with evidence (S03.thermo on the D-02 runs, which die
      in S05 before ``summary.json`` exists);
    * **markers**: ``manifest.summary_failures(summary)``.

    Rules:

    1. ``summary_keys`` of every record = the owned keys present
       (``manifest.summary_fragments``), whatever the status;
    2. success (``outcome.succeeded``): evidence or implied -> ``succeeded``,
       else ``skipped``; a marker (none occur at exit 0 at 391385c) still
       makes its stage ``failed`` and the package ``partial``;
    3. failure: the exit stage F is ``outcome.hint_stage`` if set, else the
       latest marker stage if any, else ``outcome.last_stage``, else
       ``stage_ids.INITIAL_STAGE``.  F is ``failed`` with
       ``error = outcome.error`` (never ``None``; ``"runner exited with
       status N"`` at worst).  Every marker stage is ``failed`` with the
       marker's error.  Other stages before F: evidence or implied ->
       ``succeeded``, else ``skipped``.  Stages after F: evidence ->
       ``succeeded`` (the runner checks the injector gate after the pump
       block, so S09 can finish before an S08 exit), else ``blocked``;
    4. cancel (``outcome.cancelled``, or a synthesised outcome with a cancel
       request): the in-flight stage ``outcome.last_stage`` is ``cancelled``
       when the request's reason is ``user``, else ``failed`` with the
       request's detail (``memory limit ...``); earlier stages as in rule 3;
       later stages ``blocked``;
    5. timestamps: ``started_at``/``finished_at`` from the bridge's
       ``stage_started``/``stage_finished`` events; the final stage's
       ``finished_at`` is the outcome's end; implied stages have ``None``.

    The supervisor compares the result with the bridge's provisional
    ``stage_finished`` events and emits a corrective ``stage_finished``
    (payload ``corrective: true``) for every stage whose final status
    differs or that the bridge never reported, so ``events.jsonl`` and the
    manifest agree.  ``S11.viewer`` is appended by the worker after deriving
    GLBs (M3), not here.

    Details the rules leave open, decided here:

    * the cancel rule applies when ``outcome.cancelled``, or when a request
      exists and the runner produced no exit status (``exit_code is None``:
      a synthesised outcome, or an exception racing the cancel), so the
      in-flight stage agrees with the run status the supervisor derives
      from ``CancelRequest.run_outcome()``.  Without a request (a SIGTERM
      nobody asked for through the service) the in-flight stage is
      ``failed`` with :func:`unrequested_cancel_error`;
    * *ended_at* (keyword, the supervisor's finalisation time) is "the
      outcome's end"; when omitted, the last event's ``ts`` is used.  A
      stage that started and has no ``stage_finished`` (the bridge leaves
      the last stage open) also ends at *ended_at*;
    * a stage with no ``stage_started`` event (implied, or evidenced only by
      summary keys) has no timestamps; ``skipped``/``blocked`` stages never do.
    """

    order = LEGACY_RUNNER_STAGES
    summary_map = summary if isinstance(summary, Mapping) else None
    fragments = summary_fragments(summary_map)[0] if summary_map else {}
    proven = summary_evidence(summary_map)
    seen = set(outcome.stages_seen)
    evidence = {s for s in order if s in seen or s in proven}
    if outcome.succeeded:
        evidence.add("S14.summary")
    latest = max((legacy_index(s) for s in evidence), default=-1)
    implied = {s for s in LEGACY_ALWAYS_RUN
               if s in order and s not in evidence and legacy_index(s) < latest}
    markers = {f.stage: f for f in summary_failures(summary_map)}

    started: dict[str, str] = {}
    finished: dict[str, str] = {}
    last_ts: str | None = None
    for event in events:
        last_ts = event.ts
        if event.stage is None:
            continue
        if event.type == "stage_started":
            started.setdefault(event.stage, event.ts)
        elif event.type == "stage_finished":
            finished[event.stage] = event.ts
    end_ts = ended_at or last_ts

    statuses: dict[str, tuple[str, str | None]] = {}
    if outcome.succeeded:
        for stage in order:
            if stage in markers:
                statuses[stage] = ("failed", markers[stage].error)
            elif stage in evidence or stage in implied:
                statuses[stage] = ("succeeded", None)
            else:
                statuses[stage] = ("skipped", None)
        final_stage = "S14.summary"
    else:
        cancel_mode = outcome.cancelled or (cancel is not None and outcome.exit_code is None)
        if cancel_mode:
            final_stage = _known(outcome.last_stage) or INITIAL_STAGE
            if cancel is not None:
                run_status, detail = cancel.run_outcome()
                final = ("cancelled", None) if run_status == "cancelled" else (
                    "failed", detail or f"run stopped by a {cancel.reason} cancel")
            else:
                final = ("failed", unrequested_cancel_error(outcome.cancel_trigger))
        else:
            latest_marker = max(markers, key=legacy_index) if markers else None
            final_stage = (_known(outcome.hint_stage) or latest_marker
                           or _known(outcome.last_stage) or INITIAL_STAGE)
            final = ("failed", outcome.error or f"runner exited with status {outcome.exit_code}")
        final_index = legacy_index(final_stage)
        for stage in order:
            index = legacy_index(stage)
            if stage == final_stage:
                statuses[stage] = final
            elif stage in markers and (not cancel_mode or index < final_index):
                statuses[stage] = ("failed", markers[stage].error)
            elif index < final_index:
                statuses[stage] = (
                    "succeeded" if stage in evidence or stage in implied else "skipped", None)
            elif not cancel_mode and stage in evidence:
                statuses[stage] = ("succeeded", None)
            else:
                statuses[stage] = ("blocked", None)

    records: list[StageRecord] = []
    for stage in order:
        status, error = statuses[stage]
        start = finish = None
        if status not in ("skipped", "blocked"):
            start = started.get(stage)
            finish = finished.get(stage)
            if stage == final_stage or (start is not None and finish is None):
                finish = end_ts
        records.append(StageRecord(
            id=stage, status=status, started_at=start, finished_at=finish, error=error,
            summary_keys=tuple(fragments.get(stage, {})), source="legacy_split",
        ))
    return tuple(records)


def _known(stage: str | None) -> str | None:
    """*stage* if the legacy split can report it, else ``None``."""

    return stage if stage in LEGACY_RUNNER_STAGES else None


def stage_corrections(stages: Sequence[StageRecord], events: Sequence[Any]) -> list[tuple[str, dict[str, Any]]]:
    """Corrective ``stage_finished`` events that make ``events.jsonl`` agree with *stages*.

    One ``(stage_id, payload)`` per stage whose final status differs from the
    last ``stage_finished`` the bridge emitted for it, or that the bridge
    never reported; payload ``{"status", "source": "legacy_split",
    "corrective": True}`` plus ``error`` for a failed stage.  Shared by the
    supervisor's finalisation and ``api.status``'s lost-worker path.  Pure.
    """

    reported: dict[str, Any] = {}
    for event in events:
        if event.type == "stage_finished" and event.stage is not None:
            reported[event.stage] = event.payload.get("status")
    out: list[tuple[str, dict[str, Any]]] = []
    for record in stages:
        if reported.get(record.id) == record.status:
            continue
        payload: dict[str, Any] = {"status": record.status, "source": record.source,
                                   "corrective": True}
        if record.error is not None:
            payload["error"] = record.error
        out.append((record.id, payload))
    return out
