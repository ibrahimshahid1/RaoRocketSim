"""Small, dependency-free helpers shared by the service data contracts.

Everything here is standard library only, because the API process imports the
contracts and must never import JAX, Matplotlib or the runner (plan §1.6,
"The API process never imports JAX").  The helpers cover three concerns:

* atomic JSON publication that serialises exactly like
  :func:`lrekit.optimization.run_record._write_json` (mirrored rather than
  imported, because importing ``lrekit.optimization`` pulls in JAX);
* strict canonical JSON for content digests (RW-S14-01 rejects ``default=str``);
* the strict ``from_dict`` key checks every contract uses, so a misspelled key
  is refused instead of silently dropped;
* :func:`locked`, the one lock every manifest/events writer outside the
  worker must hold (``store`` module docstring, "single-writer rule").
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

__all__ = [
    "atomic_write_json",
    "canonical_json",
    "check_document",
    "check_choice",
    "check_finite",
    "check_timestamp",
    "dataclass_to_dict",
    "json_text",
    "locked",
    "sha256_bytes",
    "sha256_file",
    "to_jsonable",
    "utc_now_iso",
]


def json_text(payload: Any) -> str:
    """Serialise *payload* exactly as ``run_record._write_json`` does.

    ``indent=2, sort_keys=True, allow_nan=False`` plus a trailing newline.  The
    byte-identical form matters: v1 manifests hash this text, and keeping the
    same serialisation keeps v1 and v2 digests comparable.
    """

    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def atomic_write_json(path: Path, payload: Any) -> str:
    """Write *payload* to *path* atomically and return the text's sha256.

    Mirrors ``lrekit.optimization.run_record._write_json`` (same text, same
    digest) with hardening:

    * the temporary file is created with ``O_CREAT | O_EXCL`` under a name
      unique per call (``.<name>.<pid>.<random>.tmp`` in the same directory),
      so two threads of one API process, or two processes, never share or
      clobber a temporary file.  ``O_EXCL`` with a random name gives the
      uniqueness of ``tempfile.mkstemp`` while keeping the umask-derived
      permissions the v1 writer produced (``mkstemp`` would force 0600);
    * the data is fsynced before ``os.replace``, so a crash cannot publish a
      truncated manifest;
    * the temporary file is removed if anything fails before the rename.

    A reader sees either the old file or the new one, never a partial write.
    Atomic publication does not serialise read-modify-write cycles: callers
    that read, change and rewrite a shared file must hold :func:`locked`.

    Raises ``ValueError`` for NaN/inf (``allow_nan=False``) and ``TypeError``
    for values JSON cannot represent; in both cases *path* is untouched.
    """

    path = Path(path)
    text = json_text(payload)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


@contextlib.contextmanager
def locked(path: Path, *, timeout_s: float | None = 30.0, poll_s: float = 0.05) -> Iterator[None]:
    """Hold an exclusive lock on *path* (created if absent) for the ``with`` body.

    Two layers, because neither alone covers both cases the service has:

    * a process-local ``threading.Lock`` per path, so two threads of one API
      process exclude each other (POSIX record locks do not, and ``flock``
      on NFS is emulated with record locks on Linux);
    * ``fcntl.flock(LOCK_EX)`` on the lock file, so separate processes (API,
      supervisor, dispatcher, a CLI) exclude each other.  The kernel drops
      the lock when its holder dies, so a SIGKILLed supervisor never leaves
      a run locked.

    Used for ``<run_dir>/.lock`` (manifest/events transitions) and
    ``<store>/local/admission.lock`` (admission and dispatch).  Lock order is
    always admission lock, then run lock, never the reverse.

    Raises ``TimeoutError`` if the lock is not obtained within *timeout_s*
    (``None`` waits forever).  Not re-entrant: acquiring the same path twice
    in one thread deadlocks until the timeout.
    """

    import fcntl

    path = Path(path)
    key = str(path.absolute())
    with _THREAD_LOCKS_GUARD:
        thread_lock = _THREAD_LOCKS.setdefault(key, threading.Lock())
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    if not thread_lock.acquire(timeout=-1 if timeout_s is None else timeout_s):
        raise TimeoutError(f"timed out after {timeout_s} s waiting for {path} (thread lock)")
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out after {timeout_s} s waiting for {path}") from None
                    time.sleep(poll_s)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    finally:
        thread_lock.release()


def canonical_json(payload: Any) -> str:
    """Strict canonical JSON used for identities (software_id, configuration_id).

    Sorted keys, no whitespace, UTF-8 kept as-is, NaN/inf refused, and no
    ``default=`` fallback: an object JSON cannot represent raises ``TypeError``
    instead of being stringified.  RW-S14-01 calls the ``default=str`` digest
    weaker for exactly that reason.
    """

    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    """Hex sha256 of *data*."""

    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> tuple[str, int]:
    """Return ``(hex sha256, byte count)`` of a file, streamed in chunks.

    Streaming keeps memory flat for the 45 MB ``regen.stl`` and larger CFD
    fields.  Raises ``OSError`` if the file cannot be read.
    """

    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def utc_now_iso() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` (the contract format)."""

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def check_timestamp(value: Any, field_name: str) -> str | None:
    """Validate an optional ISO-8601 UTC timestamp string and return it.

    Accepts a trailing ``Z`` (Python 3.10's ``fromisoformat`` does not, so it
    is translated before parsing).  A timestamp without a UTC offset is refused:
    run records cross machines (Mac, node01, cloud) and naive times are
    ambiguous.
    """

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO-8601 string, got {type(value).__name__}")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must carry a UTC offset: {value!r}")
    return value


def check_choice(value: Any, choices: Iterable[Any], field_name: str) -> Any:
    """Return *value* if it is one of *choices*, else raise ``ValueError``."""

    allowed = tuple(choices)
    if value not in allowed:
        raise ValueError(
            f"{field_name} must be one of {', '.join(map(repr, allowed))}; got {value!r}"
        )
    return value


def check_document(cls: type, doc: Any) -> dict[str, Any]:
    """Shallow-copy *doc* after checking it against dataclass *cls*'s fields.

    Unknown keys and missing required keys (fields without a default) raise
    ``ValueError`` naming the class, so a misspelled key is never silently
    ignored (the same rule ``lrekit.job_cli._build_spec`` applies).
    """

    if not isinstance(doc, Mapping):
        raise ValueError(f"{cls.__name__} document must be a mapping, got {type(doc).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(doc) - set(fields))
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {unknown}")
    missing = sorted(
        name for name, f in fields.items()
        if name not in doc
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
    )
    if missing:
        raise ValueError(f"{cls.__name__}: missing required keys {missing}")
    return dict(doc)


def check_finite(value: Any, field_name: str, *, allow_none: bool = True) -> float | None:
    """Return *value* as a finite float (or ``None`` when allowed)."""

    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return float(value)


def to_jsonable(value: Any) -> Any:
    """Convert contract values to JSON-ready builtins.

    Dataclasses use their own ``to_dict`` when they define one; tuples become
    lists and mappings become plain dicts.  Anything else is returned as-is and
    left for ``json`` to accept or refuse (no stringifying fallback).
    """

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, Path):
        return str(value)
    return value


def dataclass_to_dict(obj: Any) -> dict[str, Any]:
    """``to_dict`` body shared by the contracts: every field, JSON-ready."""

    return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
