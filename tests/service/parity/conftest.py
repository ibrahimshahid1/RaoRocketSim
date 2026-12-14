"""Golden discovery for the parity suite (JOB_SERVICE_PLAN §3 "Parity suite").

Goldens live outside git in ``builds/_goldens/<sha>/<case>/`` (``make_goldens.py``).
``$LREKIT_PARITY_GOLDENS`` overrides the goldens root and
``$LREKIT_PARITY_BASELINE`` the SHA (default 391385c; the IBR-48 merge gets
its own directory when its goldens are taken).  A test that needs a golden
skips when it is missing or still carries ``.incomplete``, so the suite is
inert on CI and on any machine that has not generated goldens.
"""

from __future__ import annotations

import functools
import json
import os
import warnings
from pathlib import Path

import pytest

from tests.service.parity.compare import (
    BASELINE_SHA,
    GOLDEN_FILENAME,
    INCOMPLETE_MARKER,
    PARITY_CASES,
    golden_dir,
)

CASE_NAMES = tuple(case.name for case in PARITY_CASES)


def parity_baseline() -> str:
    """SHA directory the parity tests read (``$LREKIT_PARITY_BASELINE``, else 391385c)."""

    return os.environ.get("LREKIT_PARITY_BASELINE", BASELINE_SHA)


def golden_state(name: str) -> tuple[Path, str]:
    """``(path, state)`` with state ``complete``, ``incomplete`` or ``missing``."""

    path = golden_dir(name, sha=parity_baseline())
    if (path / INCOMPLETE_MARKER).exists():
        return path, "incomplete"
    if (path / GOLDEN_FILENAME).is_file():
        return path, "complete"
    return path, "missing"


@functools.lru_cache(maxsize=1)
def _current_env_lock_sha256() -> str | None:
    from lrekit.service.provenance import collect_provenance

    return collect_provenance().env_lock_sha256


def warn_if_environment_differs(path: Path) -> str | None:
    """Warn (and return the message) when the golden's lock differs from this environment's.

    Goldens taken before ``provenance.service`` existed carry no lock hash
    and are not checked.
    """

    try:
        doc = json.loads((path / GOLDEN_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    golden_lock = ((doc.get("provenance") or {}).get("service") or {}).get("env_lock_sha256")
    current = _current_env_lock_sha256()
    if not golden_lock or golden_lock == current:
        return None
    message = (f"golden {path.name} was taken with env lock {golden_lock[:12]}, this environment "
               f"has {str(current)[:12]}: numeric differences may be the environment's")
    warnings.warn(message, stacklevel=2)
    return message


def require_golden(name: str) -> Path:
    """The golden directory of *name*, or skip the calling test (warns on a lock change)."""

    path, state = golden_state(name)
    if state != "complete":
        pytest.skip(f"golden {name} is {state} at {path} "
                    f"(generate with tests/service/parity/make_goldens.py)")
    warn_if_environment_differs(path)
    return path


@pytest.fixture
def golden_for():
    """``golden_for(name) -> Path``: the complete golden of *name*, or skip the test."""

    return require_golden


@pytest.fixture
def golden_states() -> dict[str, tuple[Path, str]]:
    """``{case: (path, state)}`` for every reference case."""

    return {name: golden_state(name) for name in CASE_NAMES}
