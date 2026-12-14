"""Run provenance: git, dependencies, platform, and the ``software_id`` (plan §1.6).

``provenance.json`` is written into every run directory by ``api.submit``
(what the submitter saw).  The worker's supervisor collects it again at
startup, before the job host imports the runner, because the two can differ:
a queued run may start minutes later, other agents edit this worktree
continuously, and a worker whose ``PYTHONPATH`` is lost imports the
editable install from the main checkout instead (the ``-I`` trap,
``backends/local.py``).  See :func:`provenance_differences` and
``record.RunRecordV2`` ("Provenance") for what happens on a difference.

``software_id`` is ``"sw:" + sha256(canonical JSON of the document without the
fields that do not describe the software)`` and is deliberately separate from
``configuration_id``: the same engine configuration produced by two code
versions keeps its ``configuration_id`` and differs in ``software_id``
(RW-S14-01).  Left out of the hash (:data:`SOFTWARE_ID_EXCLUDED_FIELDS`): the
collection timestamp (:data:`VOLATILE_PROVENANCE_FIELDS`, so collecting twice
from an unchanged checkout gives the same id), where the code was imported from
(``lrekit_path``: plan §1.6 does not list it, and the same commit checked out in
the main tree, a worktree or a Slurm ``git archive`` directory is the same
software), and the recorded ``JAX_*``/``XLA_*`` environment
(``numerics_env``, shown and compared, not identity).  Everything plan §1.6
lists stays in: git sha, dirty flag, ``diff_sha256`` (which covers untracked
files too, docs included: an exact identity of the tree, by owner choice
pending), branch, Python, platform, arch, packages and ``env_lock_sha256``.

``environment_id`` (``"env:" + sha256``) hashes only the installed
environment (Python, platform, arch, package versions, env lock); the worker
keys JAX's persistent compilation cache on it.

Collection is standard library only: ``git`` runs as a subprocess and package
versions come from ``importlib.metadata``, which reads installed metadata and
imports nothing, so the API process can call it without importing JAX.

The environment lock is :data:`ENV_LOCK_RELPATH`, a ``uv pip compile
--universal`` lock of ``pyproject.toml`` plus the dev, cad and cea extras
(its header says how it was generated).  ``env_lock_sha256`` is the sha256 of
that file's bytes; Slurm nodes build one venv per hash (plan §4).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from lrekit.service._io import (
    atomic_write_json,
    canonical_json,
    check_document,
    check_timestamp,
    dataclass_to_dict,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from lrekit.service.store import canonical_path

__all__ = [
    "ENV_LOCK_RELPATH",
    "FATAL_PROVENANCE_FIELDS",
    "GIT_TIMEOUT_S",
    "PROVENANCE_DISTRIBUTIONS",
    "PROVENANCE_PACKAGES",
    "PROVENANCE_SCHEMA_VERSION",
    "NUMERICS_ENV_PREFIXES",
    "SOFTWARE_ID_EXCLUDED_FIELDS",
    "VOLATILE_PROVENANCE_FIELDS",
    "Provenance",
    "collect_provenance",
    "provenance_differences",
    "read_provenance",
    "write_provenance",
]

PROVENANCE_SCHEMA_VERSION = "1.0.0"

#: Distributions whose installed versions are recorded (plan §1.6).  A missing
#: distribution is recorded as ``None``, never omitted.
PROVENANCE_PACKAGES: tuple[str, ...] = (
    "jax", "jaxlib", "optimistix", "equinox", "numpy", "scipy", "matplotlib",
    "CoolProp", "rocketcea", "cadquery", "OCP", "gmsh", "trimesh",
)

#: The installed distribution(s) behind each :data:`PROVENANCE_PACKAGES` key,
#: tried in order.  The plan names packages by import name; the version lives
#: on the distribution.  ``OCP`` is the import name of ``cadquery-ocp`` (or
#: ``cadquery-ocp-novtk``).  The PyPI distribution called ``OCP`` is an
#: unrelated "Open Collaboration Platform" package, so it is never consulted.
PROVENANCE_DISTRIBUTIONS: Mapping[str, tuple[str, ...]] = {
    **{name: (name,) for name in PROVENANCE_PACKAGES},
    "OCP": ("cadquery-ocp", "cadquery-ocp-novtk"),
}

#: The environment lock, relative to the repository root.  Its sha256 is
#: ``env_lock_sha256``.
ENV_LOCK_RELPATH = "locks/lrekit-universal.txt"

#: Fields that change on every collection without the software changing.
#: They are written to ``provenance.json`` but excluded from ``software_id``
#: and from :func:`provenance_differences`.
VOLATILE_PROVENANCE_FIELDS: tuple[str, ...] = ("collected_at",)

#: Fields left out of ``software_id`` (module docstring): the volatile ones,
#: the import location, and the recorded numerics environment.  All of them
#: stay in ``provenance.json``; all but the volatile ones are still compared by
#: :func:`provenance_differences`.
SOFTWARE_ID_EXCLUDED_FIELDS: tuple[str, ...] = (*VOLATILE_PROVENANCE_FIELDS, "lrekit_path", "numerics_env")

#: Environment variables recorded in ``Provenance.numerics_env``: the ones that
#: can change JAX/XLA numerics (``JAX_ENABLE_X64``, ``XLA_FLAGS``,
#: ``JAX_PLATFORMS``...).  A worker inherits the API process's environment,
#: so these are recorded rather than silently passed through.
NUMERICS_ENV_PREFIXES: tuple[str, ...] = ("JAX_", "XLA_")

#: Timeout of each ``git`` subprocess, in seconds.
GIT_TIMEOUT_S = 10.0

_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Provenance:
    """Contents of ``provenance.json``.

    * ``git_sha``/``git_dirty``/``diff_sha256``/``branch`` -- the checkout
      ``lrekit`` is imported from (``None`` outside a git checkout, e.g. a
      wheel, when ``git`` is missing, or when any git query fails: the record
      never claims a clean tree it could not read).  ``diff_sha256``
      identifies the uncommitted code exactly: sha256 over the bytes of
      ``git diff --binary HEAD`` (with output options pinned so user config
      cannot change the bytes; see :func:`collect_provenance`), then, for every
      untracked file (``git ls-files --others --exclude-standard -z``, sorted
      by path bytes), its path, a NUL, its bytes (streamed) and a NUL.  File
      *contents*, not names: all of ``src/lrekit/service/`` is untracked
      while IBR-50 is unmerged, and two runs with different service code
      must not share a ``software_id``.  ``None`` when clean.  ``branch`` is
      ``None`` on a detached HEAD.
    * ``python``/``platform``/``arch`` -- ``platform.python_version()``,
      ``platform.platform()``, ``platform.machine()``.
    * ``packages`` -- every :data:`PROVENANCE_PACKAGES` name -> version or
      ``None`` (looked up through :data:`PROVENANCE_DISTRIBUTIONS`).
    * ``env_lock_sha256`` -- sha256 of :data:`ENV_LOCK_RELPATH` in the
      checkout; ``None`` outside a checkout or when the file is absent.  It
      names the lock the checkout declares; ``packages`` records what is
      actually installed, so a mismatch between the two is visible.
    * ``lrekit_version`` / ``lrekit_path`` -- ``lrekit.__version__`` and the
      directory the package was imported from (catches the editable-install
      trap where ``.venv-jax`` points at a different checkout).  Recorded
      with ``store.canonical_path`` so case spellings compare equal.
    * ``collected_at`` -- when this document was collected (ISO-8601 UTC).
      Volatile: excluded from ``software_id`` and from
      :func:`provenance_differences`.  Optional so documents written before
      the field existed still load.
    * ``numerics_env`` -- the collecting process's ``JAX_*``/``XLA_*``
      environment variables (:data:`NUMERICS_ENV_PREFIXES`), sorted.  Not in
      ``software_id``; compared by :func:`provenance_differences` (as
      ``numerics_env``).  Optional so older documents still load.
    """

    python: str
    platform: str
    arch: str
    lrekit_version: str
    lrekit_path: str
    packages: Mapping[str, str | None] = field(default_factory=dict)
    git_sha: str | None = None
    git_dirty: bool | None = None
    diff_sha256: str | None = None
    branch: str | None = None
    env_lock_sha256: str | None = None
    schema_version: str = PROVENANCE_SCHEMA_VERSION
    collected_at: str | None = None
    numerics_env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("python", "platform", "arch", "lrekit_version", "lrekit_path"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"Provenance.{name} must be a non-empty string")
        packages = dict(self.packages)
        unknown = sorted(set(packages) - set(PROVENANCE_PACKAGES))
        if unknown:
            raise ValueError(f"Provenance.packages has unlisted distributions: {unknown}")
        missing = sorted(set(PROVENANCE_PACKAGES) - set(packages))
        if missing:
            raise ValueError(f"Provenance.packages must list every distribution; missing {missing}")
        if any(v is not None and not isinstance(v, str) for v in packages.values()):
            raise ValueError("Provenance.packages versions must be strings or None")
        object.__setattr__(self, "packages", {k: packages[k] for k in PROVENANCE_PACKAGES})
        if self.git_sha is not None and not _GIT_SHA_RE.match(str(self.git_sha)):
            raise ValueError("Provenance.git_sha must be a 40-hex commit id")
        if self.git_dirty is not None and not isinstance(self.git_dirty, bool):
            raise ValueError("Provenance.git_dirty must be a bool or None")
        if self.git_sha is None and (self.git_dirty is not None or self.diff_sha256 is not None):
            raise ValueError("git_dirty/diff_sha256 need a git_sha")
        if self.git_dirty is False and self.diff_sha256 is not None:
            raise ValueError("a clean tree has no diff_sha256")
        if self.git_dirty is True and self.diff_sha256 is None:
            raise ValueError("a dirty tree must record diff_sha256")
        if self.branch is not None and (not isinstance(self.branch, str) or not self.branch):
            raise ValueError("Provenance.branch must be a non-empty string or None")
        for name in ("diff_sha256", "env_lock_sha256"):
            value = getattr(self, name)
            if value is not None and not _SHA256_RE.match(str(value)):
                raise ValueError(f"Provenance.{name} must be 64 lowercase hex characters")
        if self.schema_version != PROVENANCE_SCHEMA_VERSION:
            raise ValueError(f"Provenance.schema_version must be {PROVENANCE_SCHEMA_VERSION!r}")
        check_timestamp(self.collected_at, "Provenance.collected_at")
        env = dict(self.numerics_env)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
            raise ValueError("Provenance.numerics_env must map strings to strings")
        object.__setattr__(self, "numerics_env", {k: env[k] for k in sorted(env)})

    @property
    def software_id(self) -> str:
        """``"sw:" + sha256(canonical JSON of to_dict() minus SOFTWARE_ID_EXCLUDED_FIELDS)``.

        Strict canonical JSON (``_io.canonical_json``: sorted keys, no
        ``default=str``).  Two checkouts of the same tree (same commit, same
        uncommitted bytes, same environment) get the same id wherever they
        live.
        """

        doc = self.to_dict()
        for name in SOFTWARE_ID_EXCLUDED_FIELDS:
            doc.pop(name, None)
        return "sw:" + sha256_bytes(canonical_json(doc).encode("utf-8"))

    @property
    def environment_id(self) -> str:
        """``"env:" + sha256`` of the installed environment only.

        Python, platform, arch, package versions and ``env_lock_sha256``; no
        git, no location.  Keys the worker's JAX compilation cache.
        """

        doc = {"python": self.python, "platform": self.platform, "arch": self.arch,
               "packages": dict(self.packages), "env_lock_sha256": self.env_lock_sha256}
        return "env:" + sha256_bytes(canonical_json(doc).encode("utf-8"))

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Provenance:
        return cls(**check_document(cls, doc))


#: Fields whose difference between submission and worker start fails the run
#: (``EXIT_INVALID_JOB``): the worker would run a different checkout than the
#: one the job was submitted from.  Every other difference is recorded
#: (``worker_provenance.json``, ``RunRecordV2.submitted_provenance``, a run
#: warning) and the run proceeds with what actually ran as its provenance.
FATAL_PROVENANCE_FIELDS: tuple[str, ...] = ("lrekit_path",)


def provenance_differences(submitted: Provenance, actual: Provenance) -> tuple[str, ...]:
    """Names of the fields that differ between two provenance documents, in field order.

    ``packages`` is reported as ``packages.<name>`` per differing
    distribution.  ``schema_version`` differences are reported like any
    other field.  :data:`VOLATILE_PROVENANCE_FIELDS` are never reported: two
    collections always differ in their timestamp.  Pure.
    """

    out: list[str] = []
    for name in Provenance.__dataclass_fields__:
        if name in VOLATILE_PROVENANCE_FIELDS:
            continue
        if name == "packages":
            for package in PROVENANCE_PACKAGES:
                if submitted.packages.get(package) != actual.packages.get(package):
                    out.append(f"packages.{package}")
        elif name == "numerics_env":
            if dict(submitted.numerics_env) != dict(actual.numerics_env):
                out.append(name)
        elif getattr(submitted, name) != getattr(actual, name):
            out.append(name)
    return tuple(out)


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------

class _GitUnavailable(Exception):
    """A git query failed; every git field of the document becomes ``None``."""


#: Environment variables that would point ``git`` at another repository,
#: index or object store than ``-C <root>`` names, or change ``git diff``
#: output.  Removed from the subprocess environment.
_GIT_ENV_DROP: tuple[str, ...] = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE",
    "GIT_CEILING_DIRECTORIES", "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_EXTERNAL_DIFF", "GIT_DIFF_OPTS", "GIT_DIFF_PATH_COUNTER", "GIT_DIFF_PATH_TOTAL",
)

#: ``git diff`` options that pin the output bytes regardless of user config
#: (``diff.renames``, ``diff.algorithm``, ``diff.context``, ``diff.orderFile``,
#: ``diff.noprefix``/``mnemonicPrefix``, ``diff.external``, textconv drivers,
#: ``color.diff``).  ``--binary`` implies ``--full-index``.
_GIT_DIFF_ARGS: tuple[str, ...] = (
    "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
    "--diff-algorithm=myers", "--indent-heuristic", "-U3", "--inter-hunk-context=0",
    "--src-prefix=a/", "--dst-prefix=b/", f"-O{os.devnull}", "HEAD", "--",
)


def _git_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _GIT_ENV_DROP}
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    return env


def _git_argv(root: Path, args: Sequence[str]) -> list[str]:
    # ``--no-optional-locks`` keeps ``git status``-style index refreshes from
    # taking index.lock while other agents commit in the same repository.
    return ["git", "--no-optional-locks", "-C", str(root), "-c", "core.quotepath=on", *args]


def _git_output(root: Path, args: Sequence[str], timeout_s: float,
                ok_codes: tuple[int, ...] = (0,)) -> tuple[int, bytes]:
    """Run one git query; return ``(exit code, stdout)`` or raise :class:`_GitUnavailable`."""

    try:
        done = subprocess.run(
            _git_argv(root, args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=_git_env(), timeout=timeout_s, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # no git, timeout, exec failure
        raise _GitUnavailable(str(exc)) from exc
    if done.returncode not in ok_codes:
        raise _GitUnavailable(f"git {' '.join(args[:2])} exited {done.returncode}")
    return done.returncode, done.stdout


def _git_hash_output(root: Path, args: Sequence[str], digest: Any, timeout_s: float) -> int:
    """Stream a git command's stdout into *digest*; return the byte count.

    Streaming keeps memory flat when the diff carries large binary files.  A
    timer kills git after *timeout_s*; a killed or failing git raises
    :class:`_GitUnavailable` (the partial digest is then discarded).
    """

    try:
        proc = subprocess.Popen(
            _git_argv(root, args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=_git_env(),
        )
    except OSError as exc:
        raise _GitUnavailable(str(exc)) from exc
    timer = threading.Timer(timeout_s, proc.kill)
    timer.daemon = True
    timer.start()
    size = 0
    try:
        assert proc.stdout is not None
        for chunk in iter(lambda: proc.stdout.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
        returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
    if returncode != 0:
        raise _GitUnavailable(f"git {args[0]} exited {returncode}")
    return size


def _hash_untracked_file(root: bytes, relpath: bytes, digest: Any) -> None:
    """Add ``path NUL bytes NUL`` for one untracked file to *digest*.

    A symlink contributes its target (what git would store), not the file it
    points to.  A path that is a directory (an untracked nested repository) or
    that vanished or cannot be read since ``ls-files`` listed it contributes a
    short marker instead of bytes, so the digest stays defined.
    """

    digest.update(relpath + b"\0")
    full = os.path.join(root, relpath)
    try:
        if os.path.islink(full):
            digest.update(b"\x01symlink\x00" + os.readlink(full))
        elif os.path.isdir(full):
            digest.update(b"\x01directory")
        else:
            with open(full, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
    except FileNotFoundError:
        digest.update(b"\x01missing")
    except OSError:
        digest.update(b"\x01unreadable")
    digest.update(b"\0")


def _collect_git(root: Path, timeout_s: float) -> dict[str, Any]:
    """The four git fields for *root*, or all ``None`` when any query fails.

    *root* must be the top level of its work tree: a directory nested inside
    some other repository (for example a package unpacked under a checkout)
    is not described by that repository's state.
    """

    unknown: dict[str, Any] = {"git_sha": None, "git_dirty": None, "diff_sha256": None,
                               "branch": None}
    if not root.is_dir():
        return unknown
    try:
        _, top = _git_output(root, ("rev-parse", "--show-toplevel"), timeout_s)
        toplevel = os.fsdecode(top.rstrip(b"\n"))
        if not toplevel or canonical_path(toplevel) != canonical_path(root):
            return unknown
        _, head = _git_output(root, ("rev-parse", "--verify", "HEAD"), timeout_s)
        sha = head.decode("ascii", "replace").strip()
        if not _GIT_SHA_RE.match(sha):
            return unknown  # unborn branch prints nothing; SHA-256 repos are not supported
        code, ref = _git_output(root, ("symbolic-ref", "--short", "-q", "HEAD"), timeout_s,
                                ok_codes=(0, 1))
        branch = ref.decode("utf-8", "replace").strip() if code == 0 else ""
        digest = hashlib.sha256()
        diff_bytes = _git_hash_output(root, _GIT_DIFF_ARGS, digest, timeout_s)
        _, listing = _git_output(root, ("ls-files", "--others", "--exclude-standard", "-z"),
                                 timeout_s)
    except _GitUnavailable:
        return unknown
    untracked = sorted(path for path in listing.split(b"\0") if path)
    root_bytes = os.fsencode(root)
    for relpath in untracked:
        _hash_untracked_file(root_bytes, relpath, digest)
    dirty = diff_bytes > 0 or bool(untracked)
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "diff_sha256": digest.hexdigest() if dirty else None,
        "branch": branch or None,
    }


def _distribution_version(name: str) -> str | None:
    """Installed version of distribution *name*, or ``None``; never imports it."""

    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:  # corrupt metadata must not fail a run's provenance
        return None
    return str(version) if version else None


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PROVENANCE_PACKAGES:
        versions[package] = None
        for distribution in PROVENANCE_DISTRIBUTIONS.get(package, (package,)):
            version = _distribution_version(distribution)
            if version is not None:
                versions[package] = version
                break
    return versions


def _locate_lrekit() -> tuple[Path, str]:
    """``(canonical package directory, __version__)`` of the imported ``lrekit``."""

    import lrekit  # already imported: lrekit.service is its subpackage

    module_file = getattr(lrekit, "__file__", None)
    if not module_file:
        raise RuntimeError("cannot locate the imported lrekit package (no __file__)")
    version = getattr(lrekit, "__version__", None)
    if not isinstance(version, str) or not version:
        raise RuntimeError("the imported lrekit package has no __version__")
    return canonical_path(Path(module_file).parent), version


def _default_repo_root(package_dir: Path) -> Path | None:
    """``<root>`` for a ``<root>/src/lrekit`` checkout; ``None`` for an installed wheel."""

    candidate = package_dir.parent.parent
    return candidate if (candidate / "pyproject.toml").is_file() else None


def collect_provenance(repo_root: Path | None = None, *,
                       git_timeout_s: float = GIT_TIMEOUT_S) -> Provenance:
    """Collect :class:`Provenance` for the running interpreter and checkout.

    Inputs: *repo_root* -- the checkout to describe; default is the directory
    two levels above the imported ``lrekit`` package if it holds
    ``pyproject.toml`` (same rule as ``lrekit.paths.repository_root``, but
    never falling back to the cwd: the worker's cwd is the run directory).
    *git_timeout_s* bounds each git subprocess.

    Output: a validated :class:`Provenance` with ``collected_at`` set.  Git
    fields come from ``git --no-optional-locks -C <root>``: ``rev-parse
    --show-toplevel`` (must equal *root*), ``rev-parse --verify HEAD``,
    ``symbolic-ref --short -q HEAD``, ``diff --binary HEAD`` (rename
    detection, algorithm, context, file order, prefixes, external diff and
    textconv pinned; environment variables that redirect git removed) and
    ``ls-files --others --exclude-standard -z``.  ``git_dirty`` is true when
    the diff is non-empty or an untracked file exists; ``diff_sha256`` is
    defined on :class:`Provenance`.  Outside a checkout, without git, or when
    any git query fails or times out, all four git fields are ``None``.
    Package versions come from ``importlib.metadata`` (no imports).
    ``env_lock_sha256`` hashes ``<root>/`` :data:`ENV_LOCK_RELPATH` when
    present.  ``lrekit_path`` is ``store.canonical_path`` of the imported
    package directory.  ``numerics_env`` is this process's ``JAX_*``/``XLA_*``
    environment.

    Called twice per run: by ``api.submit`` (written as ``provenance.json``)
    and by the worker's supervisor at startup, before the job host imports
    the runner (compared with :func:`provenance_differences`).

    Side effects: runs ``git`` subprocesses and reads files only.  Errors:
    never raises for a missing git, repository, lock file or package;
    raises ``RuntimeError`` only if ``lrekit`` itself cannot be located.
    """

    collected_at = utc_now_iso()
    package_dir, lrekit_version = _locate_lrekit()
    root = canonical_path(repo_root) if repo_root is not None else _default_repo_root(package_dir)

    git = (_collect_git(root, git_timeout_s) if root is not None
           else {"git_sha": None, "git_dirty": None, "diff_sha256": None, "branch": None})
    env_lock_sha256 = None
    if root is not None:
        lock = root / ENV_LOCK_RELPATH
        if lock.is_file():
            try:
                env_lock_sha256, _ = sha256_file(lock)
            except OSError:
                env_lock_sha256 = None

    return Provenance(
        python=platform.python_version(),
        platform=platform.platform(),
        arch=platform.machine() or "unknown",
        lrekit_version=lrekit_version,
        lrekit_path=str(package_dir),
        packages=_package_versions(),
        env_lock_sha256=env_lock_sha256,
        collected_at=collected_at,
        numerics_env={key: value for key, value in os.environ.items()
                      if key.startswith(NUMERICS_ENV_PREFIXES)},
        **git,
    )


def write_provenance(run_dir: Path, provenance: Provenance | None = None, *,
                     filename: str = "provenance.json") -> tuple[str, str]:
    """Write ``<run_dir>/<filename>``; return ``(file sha256, software_id)``.

    Uses ``_io.atomic_write_json``.  Collects provenance when none is given.
    The returned pair fills ``record.ProvenanceRef``.  ``api.submit`` writes
    ``provenance.json`` before the backend launches the worker, so the bundle
    is complete (plan §4 JobBundle); the supervisor writes
    ``worker_provenance.json`` when :func:`provenance_differences` is
    non-empty.  Errors: ``OSError`` from the filesystem propagates.
    """

    if provenance is None:
        provenance = collect_provenance()
    if not filename or Path(filename).name != filename:
        raise ValueError(f"provenance filename must be a bare file name, got {filename!r}")
    file_sha256 = atomic_write_json(Path(run_dir) / filename, provenance.to_dict())
    return file_sha256, provenance.software_id


def read_provenance(path: Path) -> Provenance:
    """Load and validate a ``provenance.json`` / ``worker_provenance.json``.

    Strict: unknown or missing keys and invalid values raise ``ValueError``;
    ``OSError`` and ``json.JSONDecodeError`` propagate.  The supervisor uses
    it to compare the submitted document with what it collects at startup.
    """

    with open(path, encoding="utf-8") as handle:
        return Provenance.from_dict(json.load(handle))
