"""Store identity and the single-writer machinery (IBR-50, plan §1.4, §6).

* ``canonical_path``/``backfill_id``: one build, one id, whatever the case
  spelling of the path on this case-insensitive Mac;
* ``_io.locked``: the run/admission lock excludes threads and processes and
  is released when its holder dies;
* ``_io.atomic_write_json``: concurrent writers never share a temporary file.

Fast: one short child process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import lrekit
from lrekit.service import _io, store
from lrekit.service.store import backfill_dir, backfill_id, canonical_path

SRC = Path(lrekit.__file__).resolve().parent.parent


def _mixed_case_dir(tmp_path: Path) -> tuple[Path, Path]:
    real = tmp_path / "Builds" / "Tests" / "13kn_SL_Full"
    real.mkdir(parents=True)
    other = tmp_path / "builds" / "tests" / "13kn_sl_full"
    if not other.exists():
        pytest.skip("case-sensitive filesystem: the two spellings are different directories")
    return real, other


def test_canonical_path_folds_case_spellings_into_one_backfill_id(tmp_path):
    real, other = _mixed_case_dir(tmp_path)
    assert other.resolve() != real.resolve()          # the trap Path.resolve() leaves open
    assert canonical_path(other) == canonical_path(real) == real.resolve()
    assert backfill_id(other) == backfill_id(real)
    assert backfill_dir(other, tmp_path / "store") == backfill_dir(real, tmp_path / "store")
    # a missing tail keeps its given spelling after the canonical existing prefix
    assert canonical_path(other / "Not" / "there") == real.resolve() / "Not" / "there"
    # symlinks are resolved before the spelling is fixed
    link = tmp_path / "link"
    link.symlink_to(other, target_is_directory=True)
    assert canonical_path(link) == real.resolve()


def test_walk_fallback_agrees_with_the_kernel_spelling(tmp_path):
    real, other = _mixed_case_dir(tmp_path)
    assert store._walk_spelling(other.resolve()) == real.resolve()
    kernel = store._kernel_spelling(other.resolve())
    if kernel is not None:                            # macOS F_GETPATH
        assert kernel == real.resolve()


def test_locked_serialises_read_modify_write_across_threads(tmp_path):
    counter = tmp_path / "manifest.json"
    _io.atomic_write_json(counter, {"n": 0})
    lock = tmp_path / ".lock"

    def bump() -> None:
        for _ in range(40):
            with _io.locked(lock):
                n = json.loads(counter.read_text(encoding="utf-8"))["n"]
                _io.atomic_write_json(counter, {"n": n + 1})

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert json.loads(counter.read_text(encoding="utf-8")) == {"n": 160}
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_writes_from_many_threads_never_share_a_temporary(tmp_path):
    """Unlocked concurrent writers: no collision, and the file is always one complete document."""

    path = tmp_path / "manifest.json"
    errors: list[BaseException] = []

    def write(worker: int) -> None:
        try:
            for i in range(25):
                _io.atomic_write_json(path, {"worker": worker, "i": i, "pad": "x" * 2048})
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(w,)) for w in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"worker", "i", "pad"}
    assert not list(tmp_path.glob(".*.tmp"))


def test_locked_excludes_other_processes_and_dies_with_its_holder(tmp_path):
    lock = tmp_path / ".lock"
    ready = tmp_path / "ready"
    holder = textwrap.dedent(f"""
        import time
        from pathlib import Path
        from lrekit.service import _io
        with _io.locked(Path({str(lock)!r})):
            Path({str(ready)!r}).write_text("1")
            time.sleep(60)
    """)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    proc = subprocess.Popen([sys.executable, "-s", "-c", holder], env=env, cwd=str(tmp_path),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert proc.poll() is None, proc.stderr.read().decode()[-2000:]
            assert time.monotonic() < deadline, "lock holder never started"
            time.sleep(0.05)
        with pytest.raises(TimeoutError):
            with _io.locked(lock, timeout_s=0.3):
                pass
    finally:
        proc.kill()
        proc.wait(30)
    with _io.locked(lock, timeout_s=5):              # the kernel dropped the dead holder's lock
        pass
