"""Generate the parity goldens: the unmodified legacy runner on the reference argfiles (plan §3, M0).

Each case runs exactly what a user runs, from the repository root::

    PYTHONPATH=<repo>/src MPLCONFIGDIR=/tmp/raosim-mpl <python> -m lrekit \\
        @examples/cli/<case>.args --out builds/_goldens/<sha>/<case>/out

with ``PYTHONUNBUFFERED=1`` (so stdout/stderr keep their arrival order),
``NO_COLOR=1`` and ``MPLBACKEND=Agg`` added: the worker sets the same three,
and none of them changes an output (``red()`` emits ANSI only on a TTY, and
the runner selects Agg without one).  The golden records the exit code,
``log.txt``/``streams.jsonl``, the untouched ``out/`` (``summary.json``
included), the outcome (failed stage and message, ``compare.derive_outcome``),
an inventory (sha256, size, role hints; STEP validity and volume through
CadQuery; PNG size and non-blank), wall time, peak RSS (``wait4``
``ru_maxrss``, exact) and peak physical footprint (the watchdog's measure,
sampled every 0.25 s, so a lower bound for very short runs).

Commands (run with ``.venv-jax``'s python; heavy work belongs under the
machine's heavy-run watchdog, which serialises heavy jobs between agents)::

    make_goldens.py all [--only NAME ...] [--watchdog heavy_run.py --mem-gb 6 --timeout 1500]
    make_goldens.py one NAME [--force]         # one case in this process
    make_goldens.py verify NAME --dest DIR     # repeat run into DIR, then compare with the golden
    make_goldens.py reinventory NAME           # re-measure out/ of an existing golden
    make_goldens.py show                       # table of the goldens

A golden is written in place (the runner embeds its ``--out`` path in some
outputs) and carries ``.incomplete`` until ``golden.json`` is final; the
parity tests ignore an incomplete golden.  A run killed by a signal (the
watchdog, an OOM) is never finalised: that is the machine failing, not the
baseline.  Goldens are taken only on a clean baseline: ``src/`` and ``examples/cli``
must match the SHA outside ``src/lrekit/service`` and the listed
``BASELINE_EXEMPT_PATHS`` (``--allow-dirty`` overrides, for experiments only;
the golden then records what differed).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
# Always use this checkout's lrekit, whatever the venv's editable install points at.
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tests.service.parity.compare import (  # noqa: E402
    BASELINE_SHA,
    CASES_BY_NAME,
    DEFAULT_GOLDENS_ROOT,
    GOLDEN_FILENAME,
    GOLDEN_SCHEMA,
    INCOMPLETE_MARKER,
    PARITY_CASES,
    ParityCase,
    compare,
    derive_outcome,
    inventory,
    sha256_file,
)

#: Environment the runner child gets on top of the caller's (see module docstring).
RUNNER_ENV = {
    "PYTHONUNBUFFERED": "1",
    "NO_COLOR": "1",
    "MPLBACKEND": "Agg",
}
DEFAULT_MPLCONFIGDIR = "/tmp/raosim-mpl"
#: Packages whose versions pin a golden (plan §1.6 provenance list).
PROVENANCE_PACKAGES = (
    "jax", "jaxlib", "optimistix", "equinox", "numpy", "scipy", "matplotlib", "CoolProp",
    "rocketcea", "cadquery", "cadquery-ocp", "gmsh", "trimesh", "pillow",
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO_ROOT), *args],
                          capture_output=True, text=True, check=True).stdout.strip()


#: Paths whose content decides what the runner produces; compared with the baseline SHA.
BASELINE_PATHS = ("src", "examples/cli")
SERVICE_PREFIX = "src/lrekit/service/"
#: Files outside the service that M1 may change without touching the design
#: path, each with the reason.  Their diff against the baseline is hashed into
#: the golden (``git.exempt_changes``) so the exemption stays auditable.
BASELINE_EXEMPT_PATHS: dict[str, str] = {
    "src/lrekit/job_cli.py": (
        "M1 hook: adds the 'lrekit service backfill' verb only.  lrekit.cli.main "
        "dispatches to job_cli only when argv[1] is a job verb; '@<argfile>' is not, "
        "so `python -m lrekit @... --out ...` still falls through to the unchanged runner."
    ),
}


def baseline_state(sha: str) -> dict[str, Any]:
    """Git facts that make a golden a baseline golden.

    ``src_changes_outside_service`` lists every path under
    :data:`BASELINE_PATHS` that differs from *sha* (working-tree changes,
    commits since *sha*, untracked files), except the job service itself and
    :data:`BASELINE_EXEMPT_PATHS`, which are reported in ``exempt_changes``
    with the sha256 of their diff.  It must be empty for a golden to be
    taken: HEAD may move past *sha* (the M1 commits touch only the service)
    as long as the code the runner executes is the baseline's.
    """

    head = _git("rev-parse", "HEAD")
    changed = _git("diff", "--name-only", sha, "--", *BASELINE_PATHS).splitlines()
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *BASELINE_PATHS).splitlines()
    paths = sorted({p for p in (*changed, *untracked) if p and not p.startswith(SERVICE_PREFIX)})
    exempt = {}
    for path in paths:
        if path in BASELINE_EXEMPT_PATHS:
            diff = _git("diff", "--binary", sha, "--", path)
            exempt[path] = {"diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
                            "reason": BASELINE_EXEMPT_PATHS[path]}
    return {
        "head": head,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "head_matches_baseline": head.startswith(sha),
        "src_changes_outside_service": [p for p in paths if p not in exempt],
        "exempt_changes": exempt,
        "runner_sha256": sha256_file(REPO_ROOT / "src/lrekit/application/runner.py"),
    }


def provenance() -> dict[str, Any]:
    import lrekit

    packages = {}
    for name in PROVENANCE_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    from lrekit.service.provenance import collect_provenance

    service = collect_provenance()
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "lrekit_path": str(Path(lrekit.__file__).resolve().parent),
        "packages": packages,
        # plan §9 risk 3: pin the golden to the job service's identities; the
        # lock is locks/lrekit-universal.txt (uv pip compile --universal)
        "service": {
            "software_id": service.software_id,
            "environment_id": service.environment_id,
            "env_lock_sha256": service.env_lock_sha256,
            "git_sha": service.git_sha,
            "git_dirty": service.git_dirty,
        },
    }


# --------------------------------------------------------------------------- #
# Memory measurement of the runner child                                       #
# --------------------------------------------------------------------------- #

_RUSAGE_INFO_V2 = 2
_FOOTPRINT_OFFSET = 16 + 7 * 8  # rusage_info_v2: uuid[16], then uint64s; ri_phys_footprint is the 8th
try:
    _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True) if sys.platform == "darwin" else None
except OSError:  # pragma: no cover
    _LIBPROC = None


def _footprint_bytes(pid: int) -> int:
    """Physical footprint (macOS, the watchdog's measure) or VmRSS (Linux); 0 if unknown."""

    if _LIBPROC is not None:
        buf = ctypes.create_string_buffer(512)
        if _LIBPROC.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(_RUSAGE_INFO_V2), buf) != 0:
            return 0
        return int.from_bytes(buf.raw[_FOOTPRINT_OFFSET:_FOOTPRINT_OFFSET + 8], "little")
    try:
        with open(f"/proc/{pid}/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _tree(root: int) -> list[int]:
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True,
                             timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return [root]
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    seen, stack = [], [root]
    while stack:
        pid = stack.pop()
        seen.append(pid)
        stack.extend(children.get(pid, []))
    return seen


class _FootprintMonitor(threading.Thread):
    """Samples the runner's process-tree footprint every 0.25 s; keeps the peak.

    A run shorter than one interval gets one sample, so its footprint is a
    lower bound; ``ru_maxrss`` from ``wait4`` is exact for any length.
    """

    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.interval_s = interval_s
        self.peak = 0
        self.samples = 0
        self.stopped = threading.Event()

    def run(self) -> None:
        while not self.stopped.is_set():
            total = sum(_footprint_bytes(pid) for pid in _tree(self.pid))
            self.peak = max(self.peak, total)
            self.samples += 1
            self.stopped.wait(self.interval_s)


# --------------------------------------------------------------------------- #
# Running one case                                                             #
# --------------------------------------------------------------------------- #

def _pump(stream_name: str, pipe: Any, sink: list[tuple[str, str]], lock: threading.Lock,
          log: Any, streams: Any) -> None:
    for raw in iter(pipe.readline, b""):
        line = raw.decode("utf-8", errors="replace")
        with lock:
            sink.append((stream_name, line))
            log.write(line)
            log.flush()
            streams.write(json.dumps([stream_name, line.rstrip("\n")], ensure_ascii=False) + "\n")
    pipe.close()


def _prepare_dest(dest: Path, *, force: bool) -> None:
    if dest.exists() and any(dest.iterdir()):
        if not force:
            raise SystemExit(f"{dest} exists; pass --force to regenerate it")
        if not ((dest / GOLDEN_FILENAME).exists() or (dest / INCOMPLETE_MARKER).exists()):
            raise SystemExit(f"{dest} is not a golden directory; refusing to delete it")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / INCOMPLETE_MARKER).write_text(f"started {_utc_now()} pid {os.getpid()}\n")


def _write_json_atomic(path: Path, doc: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def out_argument(out_dir: Path) -> str:
    """The ``--out`` value: repository-relative when inside the checkout (as a user types it)."""

    try:
        return str(out_dir.relative_to(REPO_ROOT))
    except ValueError:
        return str(out_dir)


def runner_command(case: ParityCase, out_given: str, *, python: str | None = None) -> list[str]:
    """``<python> -m lrekit @<argfile> --out <out>``, run with cwd = repository root."""

    return [python or sys.executable, "-m", "lrekit", f"@{case.argfile}", "--out", out_given]


def run_case(case: ParityCase, dest: Path, *, sha: str, force: bool = False,
             allow_dirty: bool = False,
             mplconfigdir: str = DEFAULT_MPLCONFIGDIR) -> dict[str, Any]:
    """Run *case* with the legacy runner into the golden directory *dest*; return golden.json."""

    state = baseline_state(sha)
    if state["src_changes_outside_service"] and not allow_dirty:
        raise SystemExit(f"code differs from baseline {sha} outside src/lrekit/service: "
                         f"{state['src_changes_outside_service'][:5]}; pass --allow-dirty")
    _prepare_dest(dest, force=force)
    out_dir = dest / "out"
    out_given = out_argument(out_dir)
    command = runner_command(case, out_given)
    env_overrides = {**RUNNER_ENV, "PYTHONPATH": str(REPO_ROOT / "src"), "MPLCONFIGDIR": mplconfigdir}
    env = {**os.environ, **env_overrides}

    pairs: list[tuple[str, str]] = []
    lock = threading.Lock()
    started_at = _utc_now()
    t0 = time.monotonic()
    with open(dest / "log.txt", "w", encoding="utf-8") as log, \
            open(dest / "streams.jsonl", "w", encoding="utf-8") as streams:
        proc = subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        monitor = _FootprintMonitor(proc.pid)
        monitor.start()
        readers = [threading.Thread(target=_pump, args=(name, pipe, pairs, lock, log, streams), daemon=True)
                   for name, pipe in (("stdout", proc.stdout), ("stderr", proc.stderr))]
        for reader in readers:
            reader.start()
        _pid, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        wall_s = time.monotonic() - t0
        monitor.stopped.set()
        for reader in readers:
            reader.join()
        monitor.join()
    exit_code = proc.returncode
    ended_at = _utc_now()
    peak_rss = usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024
    run = {
        "exit_code": exit_code,
        "wall_s": round(wall_s, 2),
        "peak_rss_bytes": int(peak_rss),
        "peak_footprint_bytes": int(monitor.peak),
        "footprint_samples": monitor.samples,
        "started_at": started_at,
        "ended_at": ended_at,
    }
    if exit_code < 0:
        raise SystemExit(f"{case.name}: runner killed by signal {-exit_code} after {wall_s:.0f} s; "
                         f"golden left incomplete in {dest}")

    summary = None
    if (out_dir / "summary.json").is_file():
        try:
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        except ValueError:
            summary = None
    outcome = derive_outcome(pairs, exit_code=exit_code, summary=summary)
    t_inv = time.monotonic()
    entries = inventory(out_dir) if out_dir.is_dir() else []
    doc = {
        "schema": GOLDEN_SCHEMA,
        "baseline_sha": sha,
        "case": {"name": case.name, "argfile": case.argfile, "expect": case.expect, "note": case.note,
                 "argfile_sha256": sha256_file(REPO_ROOT / case.argfile)},
        "command": command,
        "cwd": str(REPO_ROOT),
        "env_overrides": env_overrides,
        "repo_root": str(REPO_ROOT),
        "out_dir": {"given": out_given, "absolute": str(out_dir.resolve())},
        "git": state,
        "provenance": provenance(),
        "run": run,
        "summary_present": summary is not None,
        "outcome": outcome,
        "inventory_s": round(time.monotonic() - t_inv, 2),
        "inventory": entries,
        "generated_at": _utc_now(),
    }
    _write_json_atomic(dest / GOLDEN_FILENAME, doc)
    (dest / INCOMPLETE_MARKER).unlink()
    return doc


def _brief(doc: dict[str, Any]) -> dict[str, Any]:
    outcome, run = doc["outcome"], doc["run"]
    steps = [e for e in doc["inventory"] if e["format"] == "step"]
    pngs = [e for e in doc["inventory"] if e["format"] == "png"]
    return {
        "case": doc["case"]["name"],
        "kind": outcome["kind"],
        "expected": doc["case"]["expect"],
        "exit_code": run["exit_code"],
        "failed_stage": outcome["failed_stage"],
        "message": outcome["message"],
        "files": len(doc["inventory"]),
        "step_valid": f"{sum(1 for e in steps if e.get('step', {}).get('valid'))}/{len(steps)}",
        "png_nonblank": f"{sum(1 for e in pngs if e.get('png', {}).get('nonblank'))}/{len(pngs)}",
        "wall_s": run["wall_s"],
        "peak_rss_gb": round(run["peak_rss_bytes"] / 1024 ** 3, 3),
        "peak_footprint_gb": round(run["peak_footprint_bytes"] / 1024 ** 3, 3),
        "watchdog": doc.get("watchdog"),
    }


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #

def _case(name: str) -> ParityCase:
    try:
        return CASES_BY_NAME[name]
    except KeyError:
        raise SystemExit(f"unknown case {name!r}; known: {', '.join(CASES_BY_NAME)}") from None


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=DEFAULT_GOLDENS_ROOT,
                        help="goldens root holding <sha>/ (default builds/_goldens)")
    parser.add_argument("--sha", default=BASELINE_SHA)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--mplconfigdir", default=DEFAULT_MPLCONFIGDIR)


def _cmd_one(args: argparse.Namespace) -> int:
    case = _case(args.name)
    doc = run_case(case, args.root / args.sha / case.name, sha=args.sha, force=args.force,
                   allow_dirty=args.allow_dirty,
                   mplconfigdir=args.mplconfigdir)
    brief = _brief(doc)
    print(json.dumps(brief))
    if brief["kind"] != brief["expected"]:
        print(f"WARNING: {case.name} was expected to be a {case.expect} golden at {args.sha}, "
              f"got {brief['kind']}", file=sys.stderr)
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    names = args.only or [case.name for case in PARITY_CASES]
    side = args.root / args.sha / "_watchdog"
    side.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name in names:
        _case(name)
        cmd = [sys.executable, str(Path(__file__).resolve()), "one", name, "--root", str(args.root),
               "--sha", args.sha, "--mplconfigdir", args.mplconfigdir]
        cmd += ["--force"] if args.force else []
        cmd += ["--allow-dirty"] if args.allow_dirty else []
        status_path = side / f"{name}.json"
        if args.watchdog:
            cmd = ["/usr/bin/python3", str(args.watchdog), "--mem-gb", str(args.mem_gb),
                   "--timeout", str(args.timeout), "--log", str(side / f"{name}.log"),
                   "--status-json", str(status_path), "--", *cmd]
        print(f"[{_utc_now()}] {name}: {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        golden = args.root / args.sha / name / GOLDEN_FILENAME
        if golden.is_file() and not (golden.parent / INCOMPLETE_MARKER).exists():
            doc = json.loads(golden.read_text(encoding="utf-8"))
            if args.watchdog and status_path.is_file():
                doc["watchdog"] = json.loads(status_path.read_text(encoding="utf-8"))
                _write_json_atomic(golden, doc)
            print(json.dumps(_brief(doc)), flush=True)
        else:
            failures += 1
            print(f"{name}: no golden produced (exit {rc}); see {side / (name + '.log')}", flush=True)
    return 1 if failures else 0


def _cmd_verify(args: argparse.Namespace) -> int:
    case = _case(args.name)
    golden = args.root / args.sha / case.name
    if not (golden / GOLDEN_FILENAME).is_file():
        raise SystemExit(f"no golden at {golden}")
    run_case(case, args.dest, sha=args.sha, force=args.force,
             allow_dirty=args.allow_dirty,
             mplconfigdir=args.mplconfigdir)
    report = compare(golden, args.dest)
    print(report.format())
    _write_json_atomic(args.dest / "parity_report.json", report.to_dict())
    return 0 if report.ok else 1


def _cmd_reinventory(args: argparse.Namespace) -> int:
    case = _case(args.name)
    golden = args.root / args.sha / case.name
    doc = json.loads((golden / GOLDEN_FILENAME).read_text(encoding="utf-8"))
    earlier = {entry["path"]: entry for entry in doc.get("inventory") or ()}
    doc["inventory"] = inventory(golden / "out", reuse=earlier) if (golden / "out").is_dir() else []
    doc["reinventoried_at"] = _utc_now()
    _write_json_atomic(golden / GOLDEN_FILENAME, doc)
    print(json.dumps(_brief(doc)))
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    for case in PARITY_CASES:
        golden = args.root / args.sha / case.name
        if (golden / INCOMPLETE_MARKER).exists():
            print(json.dumps({"case": case.name, "state": "incomplete"}))
        elif (golden / GOLDEN_FILENAME).is_file():
            print(json.dumps(_brief(json.loads((golden / GOLDEN_FILENAME).read_text(encoding="utf-8")))))
        else:
            print(json.dumps({"case": case.name, "state": "missing"}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("one", help="run one case in this process")
    one.add_argument("name")
    one.add_argument("--force", action="store_true")
    _common(one)
    every = sub.add_parser("all", help="run every case (or --only), one at a time")
    every.add_argument("--only", nargs="+")
    every.add_argument("--force", action="store_true")
    every.add_argument("--watchdog", type=Path, help="heavy_run.py to wrap each case in")
    every.add_argument("--mem-gb", type=float, default=6.0)
    every.add_argument("--timeout", type=float, default=1500.0)
    _common(every)
    verify = sub.add_parser("verify", help="repeat a case into --dest and compare with its golden")
    verify.add_argument("name")
    verify.add_argument("--dest", type=Path, required=True)
    verify.add_argument("--force", action="store_true")
    _common(verify)
    reinv = sub.add_parser("reinventory", help="re-measure an existing golden's out/")
    reinv.add_argument("name")
    _common(reinv)
    show = sub.add_parser("show", help="print one line per golden")
    _common(show)
    args = parser.parse_args(argv)
    args.root = Path(os.path.abspath(args.root))
    if getattr(args, "dest", None) is not None:
        args.dest = Path(os.path.abspath(args.dest))
    handler = {"one": _cmd_one, "all": _cmd_all, "verify": _cmd_verify,
               "reinventory": _cmd_reinventory, "show": _cmd_show}[args.command]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
