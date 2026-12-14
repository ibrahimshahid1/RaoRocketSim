"""Process helpers for the worker's supervisor and LocalBackend: liveness, trees, memory.

Standard library only (``ctypes`` on macOS, ``/proc`` on Linux), so the
supervisor never imports anything heavy.  The memory measure mirrors the
shared ``heavy_run.py`` watchdog on this Mac, so the service's limits and the
watchdog's agree on what a footprint is:

* macOS: ``proc_pid_rusage(pid, RUSAGE_INFO_V2)`` ``ri_phys_footprint``
  (libproc via ``ctypes``) -- what Activity Monitor calls Memory and what
  jetsam acts on.  It counts compressed pages, which a ``ps rss`` sum leaves
  out (on 2026-12-12 a run capped at 10 GB "RSS" reached a 31 GB footprint);
* Linux (node01/02/04, M5): ``VmRSS`` from ``/proc/<pid>/status``.

Process trees are built from parent pids, not process groups, because the
job host is in the supervisor's group and must be measured without it.

Process table source, per platform:

* macOS: ``proc_listallpids`` + ``proc_pidinfo(PROC_PIDT_SHORTBSDINFO)``
  (pid, ppid, pgid, status) through libproc.  That call fails with
  ``ESRCH`` for a zombie, which is how a zombie is told from a live process
  without spawning ``ps``.  If libproc is unusable the module falls back to
  ``ps -A -o pid=,ppid=,pgid=,stat=``.
* Linux: ``/proc/<pid>/stat`` (state, ppid, pgrp).

Every helper is best-effort: an unreadable process table degrades to the
documented fallback instead of raising, because the supervisor's monitor
loop and ``api.status`` must keep going.

Process identity (pid reuse).  A pid alone does not name a process: on this
Mac about 26 000 pids are allocated per hour, so the 99 999-pid space wraps
in about four hours, a reboot restarts it, and 88 % of processes lead their
own process group (so "pid == pgid" proves nothing either).  Anything that
is persisted and later used to signal a process therefore records
:func:`process_start` next to the pid, and :func:`same_process` checks both
before a signal is sent:

* macOS: ``sysctl(CTL_KERN, KERN_PROC, KERN_PROC_PID, pid)`` ->
  ``kinfo_proc.kp_proc.p_starttime`` (a ``timeval`` at offset 0), readable for
  every user's processes and for zombies (``proc_pidinfo(PROC_PIDTBSDINFO)``
  answers ``EPERM`` for other users, so it is not used);
* Linux: ``/proc/<pid>/stat`` field 22 (start time in clock ticks since boot)
  plus ``/proc/sys/kernel/random/boot_id``, so a token from before a reboot
  never matches.

Tokens are opaque strings (``darwin:<sec>.<usec>``, ``linux:<boot_id>:<ticks>``)
compared for equality only.
"""

from __future__ import annotations

import ctypes
import errno
import os
import struct
import subprocess
import sys
from dataclasses import dataclass

__all__ = [
    "ISOLATION_FLAGS",
    "ProcInfo",
    "boot_time",
    "footprint_bytes",
    "group_pids",
    "kill_tree",
    "pid_alive",
    "process_start",
    "process_table",
    "same_process",
    "tree_footprint_bytes",
    "tree_pids",
]

# Interpreter flags for every service child process.  ``-s`` drops the user
# site-packages; ``-P`` (Python >= 3.11 only) keeps the child's cwd/script dir
# off ``sys.path``.  Never ``-I``: it would also drop ``PYTHONPATH`` and import
# whatever ``lrekit`` site-packages points at.  On 3.10 (still allowed by
# pyproject) ``-P`` is an unknown option, so it is left out there; the children
# run with an explicit cwd, so the script-dir entry stays harmless.  The child
# interpreter is assumed to be the same version as this one (the default:
# ``sys.executable``).
ISOLATION_FLAGS: tuple[str, ...] = ("-s", "-P") if sys.version_info >= (3, 11) else ("-s",)

_IS_DARWIN = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")

# libproc constants (sys/proc_info.h).
_PROC_PIDT_SHORTBSDINFO = 13
_SHORTBSDINFO_SIZE = 64  # struct proc_bsdshortinfo
_SHORTBSDINFO_HEAD = struct.Struct("<IIII")  # pbsi_pid, pbsi_ppid, pbsi_pgid, pbsi_status
_SZOMB = 5  # pbsi_status of a zombie (sys/proc.h); proc_pidinfo usually fails first
_RUSAGE_INFO_V2 = 2
_FOOTPRINT_OFFSET = 16 + 7 * 8  # rusage_info_v2: uuid[16], then uint64s; ri_phys_footprint is the 8th
_PS_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class ProcInfo:
    """One row of the process table: identity plus whether it is a zombie."""

    pid: int
    ppid: int
    pgid: int
    zombie: bool


def _load_libproc() -> ctypes.CDLL | None:
    if not _IS_DARWIN:
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                     ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.proc_listallpids.restype = ctypes.c_int
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        return lib
    except (OSError, AttributeError):
        return None


_LIBPROC = _load_libproc()


def _load_libc() -> ctypes.CDLL | None:
    if not _IS_DARWIN:
        return None
    try:
        lib = ctypes.CDLL(None, use_errno=True)
        lib.sysctl.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p,
                               ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
        lib.sysctl.restype = ctypes.c_int
        lib.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                     ctypes.c_void_p, ctypes.c_size_t]
        lib.sysctlbyname.restype = ctypes.c_int
        return lib
    except (OSError, AttributeError):
        return None


_LIBC = _load_libc()

# sysctl constants (sys/sysctl.h) and the kinfo_proc layout used here.
_CTL_KERN, _KERN_PROC, _KERN_PROC_PID = 1, 14, 1
_KINFO_PROC_BUFSIZE = 1024          # sizeof(struct kinfo_proc) is 648 on 64-bit macOS
_TIMEVAL = struct.Struct("<qi")     # p_starttime: tv_sec (long), tv_usec (int)


# ---------------------------------------------------------------------------
# per-pid info
# ---------------------------------------------------------------------------


def _darwin_info(pid: int) -> ProcInfo | None | bool:
    """libproc row for *pid*; ``None`` = gone or zombie; ``False`` = libproc could not tell."""

    if _LIBPROC is None:
        return False
    buf = ctypes.create_string_buffer(_SHORTBSDINFO_SIZE)
    ctypes.set_errno(0)
    got = _LIBPROC.proc_pidinfo(pid, _PROC_PIDT_SHORTBSDINFO, 0, buf, _SHORTBSDINFO_SIZE)
    if got == _SHORTBSDINFO_SIZE:
        rpid, ppid, pgid, status = _SHORTBSDINFO_HEAD.unpack_from(buf.raw, 0)
        if rpid != pid:
            return False
        return ProcInfo(pid=pid, ppid=int(ppid), pgid=int(pgid), zombie=status == _SZOMB)
    err = ctypes.get_errno()
    if err == errno.ESRCH:
        return None  # no such process, or a zombie (its task is gone)
    return False  # EPERM or anything else: let the caller fall back


def _linux_info(pid: int) -> ProcInfo | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            data = fh.read().decode("utf-8", "replace")
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError:
        return None
    return _parse_linux_stat(pid, data)


def _parse_linux_stat(pid: int, data: str) -> ProcInfo | None:
    # comm is in parentheses and may contain spaces or ')'; split after the last ')'.
    close = data.rfind(")")
    if close < 0:
        return None
    fields = data[close + 1:].split()
    if len(fields) < 3:
        return None
    state = fields[0]
    try:
        ppid, pgrp = int(fields[1]), int(fields[2])
    except ValueError:
        return None
    return ProcInfo(pid=pid, ppid=ppid, pgid=pgrp, zombie=state in ("Z", "X", "x"))


def _ps_table() -> list[ProcInfo] | None:
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,stat="],
                             capture_output=True, text=True, timeout=_PS_TIMEOUT_S,
                             stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows: list[ProcInfo] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4 or not all(p.isdigit() for p in parts[:3]):
            continue
        rows.append(ProcInfo(pid=int(parts[0]), ppid=int(parts[1]), pgid=int(parts[2]),
                             zombie=parts[3].startswith("Z")))
    return rows


def _info(pid: int) -> ProcInfo | None:
    """Row for one *pid* (``None`` if gone); a zombie is returned with ``zombie=True``."""

    if pid <= 0:
        return None
    if _IS_LINUX:
        return _linux_info(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # exists, owned by someone else
    except OSError:
        return None
    if _IS_DARWIN:
        got = _darwin_info(pid)
        if isinstance(got, ProcInfo):
            return got
        if got is None:
            # os.kill succeeded but libproc says ESRCH: a zombie.
            try:
                pgid = os.getpgid(pid)
            except OSError:
                pgid = -1
            return ProcInfo(pid=pid, ppid=-1, pgid=pgid, zombie=True)
    table = _ps_table()
    if table is not None:
        for row in table:
            if row.pid == pid:
                return row
        return None
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return None
    except OSError:
        pgid = -1
    return ProcInfo(pid=pid, ppid=-1, pgid=pgid, zombie=False)


# ---------------------------------------------------------------------------
# process table
# ---------------------------------------------------------------------------


def _darwin_all_pids() -> list[int] | None:
    if _LIBPROC is None:
        return None
    count = _LIBPROC.proc_listallpids(None, 0)
    if count <= 0:
        return None
    for _ in range(4):
        cap = count + 256
        arr = (ctypes.c_int * cap)()
        got = _LIBPROC.proc_listallpids(arr, ctypes.sizeof(arr))
        if got <= 0:
            return None
        if got < cap:
            return [int(p) for p in arr[:got] if p > 0]
        count = got
    return None


def process_table() -> list[ProcInfo]:
    """Every process this user can see, zombies flagged; ``[]`` if the table is unreadable."""

    if _IS_LINUX:
        rows: list[ProcInfo] = []
        try:
            names = os.listdir("/proc")
        except OSError:
            return []
        for name in names:
            if name.isdigit():
                row = _linux_info(int(name))
                if row is not None:
                    rows.append(row)
        return rows
    if _IS_DARWIN:
        pids = _darwin_all_pids()
        if pids is not None:
            rows = []
            fallback = False
            for pid in pids:
                got = _darwin_info(pid)
                if isinstance(got, ProcInfo):
                    rows.append(got)
                elif got is None:
                    # Listed but ESRCH: a zombie or it just exited.  Keep it as a
                    # zombie row only if it still exists.
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        continue
                    except OSError:
                        pass
                    try:
                        pgid = os.getpgid(pid)
                    except OSError:
                        pgid = -1
                    rows.append(ProcInfo(pid=pid, ppid=-1, pgid=pgid, zombie=True))
                else:
                    fallback = True
                    break
            if not fallback:
                return rows
    return _ps_table() or []


# ---------------------------------------------------------------------------
# public helpers
# ---------------------------------------------------------------------------


def pid_alive(pid: int, *, pgid: int | None = None) -> bool:
    """True when *pid* exists (``os.kill(pid, 0)``; ``EPERM`` counts as alive).

    With *pgid*, also require ``os.getpgid(pid) == pgid``.  That is **not** a
    guard against pid reuse: most macOS processes lead their own group, so a
    reused pid usually passes it.  Callers that act on a persisted pid use
    :func:`same_process` (start-time identity) instead.  A zombie counts as
    dead (macOS: libproc's short BSD info fails with ``ESRCH``, the ``ps -o
    stat=`` ``Z`` state; Linux: state ``Z`` in ``/proc/<pid>/stat``).
    """

    try:
        info = _info(int(pid))
    except Exception:  # noqa: BLE001 - liveness must never raise
        return False
    if info is None or info.zombie:
        return False
    if pgid is not None:
        actual = info.pgid
        if actual < 0:
            try:
                actual = os.getpgid(pid)
            except OSError:
                return False
        return actual == int(pgid)
    return True


def _linux_boot_id() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
            value = fh.read().strip()
    except OSError:
        return None
    return value or None


def process_start(pid: int) -> str | None:
    """Opaque start-time token of *pid* (module docstring), or ``None``.

    ``None`` when the process does not exist (a zombie still has its token)
    or the platform gives no start time.  Two tokens are equal exactly when
    they name the same process incarnation, so ``(pid, token)`` survives pid
    reuse and reboots.
    """

    try:
        pid = int(pid)
        if pid <= 0:
            return None
        if _IS_DARWIN and _LIBC is not None:
            mib = (ctypes.c_int * 4)(_CTL_KERN, _KERN_PROC, _KERN_PROC_PID, pid)
            buf = ctypes.create_string_buffer(_KINFO_PROC_BUFSIZE)
            size = ctypes.c_size_t(_KINFO_PROC_BUFSIZE)
            if _LIBC.sysctl(mib, 4, buf, ctypes.byref(size), None, 0) != 0 or size.value < _TIMEVAL.size:
                return None  # size 0: no such process
            sec, usec = _TIMEVAL.unpack_from(buf.raw, 0)
            if sec <= 0:
                return None
            return f"darwin:{sec}.{usec:06d}"
        if _IS_LINUX:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                data = fh.read().decode("utf-8", "replace")
            fields = data[data.rfind(")") + 1:].split()
            boot = _linux_boot_id()
            if len(fields) < 20 or boot is None:
                return None
            return f"linux:{boot}:{int(fields[19])}"
    except (OSError, ValueError):
        return None
    return None


def same_process(pid: int, start: str | None, *, pgid: int | None = None) -> bool:
    """True when *pid* is alive (not a zombie), still has start token *start*, and
    (with *pgid*) is still in that group.

    The check every persisted-pid signal goes through.  ``start=None`` (a
    record written before tokens existed, or a platform without them) is
    never confirmed: the caller must then assume the process is gone and send
    nothing.
    """

    if not start:
        return False
    if not pid_alive(pid, pgid=pgid):
        return False
    return process_start(pid) == start


def boot_time() -> float | None:
    """When this machine booted, seconds since the epoch; ``None`` if unknown.

    macOS ``sysctl kern.boottime``; Linux ``btime`` in ``/proc/stat``.  Used to
    discard handles that predate the current boot (a pid recorded before a
    reboot names nothing now).
    """

    try:
        if _IS_DARWIN and _LIBC is not None:
            buf = ctypes.create_string_buffer(16)
            size = ctypes.c_size_t(16)
            if _LIBC.sysctlbyname(b"kern.boottime", buf, ctypes.byref(size), None, 0) != 0:
                return None
            sec, usec = _TIMEVAL.unpack_from(buf.raw, 0)
            return sec + usec / 1e6 if sec > 0 else None
        if _IS_LINUX:
            with open("/proc/stat", encoding="ascii", errors="replace") as fh:
                for line in fh:
                    if line.startswith("btime "):
                        return float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def group_pids(pgid: int) -> list[int]:
    """Live (non-zombie) members of process group *pgid*, ascending; ``[]`` when empty.

    macOS: libproc (``ps -A -o pid=,pgid=,stat=`` fallback); Linux:
    ``/proc/*/stat`` fields ``pgrp`` and ``state``.  ``os.killpg(pgid, 0)``
    is not enough: it succeeds for a group that holds only zombies.  This is
    how LocalBackend tells "the worker is gone" (``lost``) from "the
    supervisor died but its job host is still running" (an orphan that may
    still append to ``events.jsonl``, so nobody else may write the run yet).
    On error, returns ``[pgid]`` if ``pid_alive(pgid)`` else ``[]``.
    """

    pgid = int(pgid)
    try:
        if pgid <= 0:
            return []
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return []  # no process at all in the group: no table scan needed
        except PermissionError:
            pass
        rows = process_table()
        if not rows:
            raise OSError("process table unreadable")
        return sorted(r.pid for r in rows if r.pgid == pgid and not r.zombie)
    except Exception:  # noqa: BLE001 - documented fallback
        return [pgid] if pid_alive(pgid) else []


def _children_map(rows: list[ProcInfo]) -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for row in rows:
        if row.ppid >= 0 and row.ppid != row.pid:
            kids.setdefault(row.ppid, []).append(row.pid)
    for pids in kids.values():
        pids.sort()
    return kids


def _tree_levels(root: int) -> list[list[int]]:
    """``[[root], [children], [grandchildren], ...]`` by parent pid; ``[[root]]`` on error."""

    try:
        rows = process_table()
    except Exception:  # noqa: BLE001
        rows = []
    if not rows:
        return [[root]]
    kids = _children_map(rows)
    levels: list[list[int]] = [[root]]
    seen = {root}
    while True:
        nxt = [c for p in levels[-1] for c in kids.get(p, []) if c not in seen]
        if not nxt:
            return levels
        seen.update(nxt)
        levels.append(nxt)


def tree_pids(root: int) -> list[int]:
    """*root* and all its descendants by parent pid, root first; ``[root]`` on error."""

    return [pid for level in _tree_levels(int(root)) for pid in level]


def footprint_bytes(pid: int) -> int:
    """Memory footprint of one process (see module docstring); 0 if it vanished."""

    pid = int(pid)
    if pid <= 0:
        return 0
    if _IS_DARWIN and _LIBPROC is not None:
        buf = ctypes.create_string_buffer(512)
        if _LIBPROC.proc_pid_rusage(pid, _RUSAGE_INFO_V2, buf) != 0:
            return 0
        return int.from_bytes(buf.raw[_FOOTPRINT_OFFSET:_FOOTPRINT_OFFSET + 8], "little")
    if _IS_LINUX:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        return int(parts[1]) * 1024 if len(parts) >= 2 else 0
        except OSError:
            return 0
        return 0
    return 0


def tree_footprint_bytes(root: int) -> int:
    """Sum of :func:`footprint_bytes` over :func:`tree_pids`."""

    return sum(footprint_bytes(pid) for pid in tree_pids(root))


def kill_tree(root: int, sig: int) -> list[int]:
    """Send *sig* to *root*'s descendants (deepest first), then *root*; return the pids signalled.

    ``ProcessLookupError`` for a pid that vanished meanwhile is ignored (and
    the pid is left out of the result).  Used by the supervisor to SIGKILL
    the job host without killing itself (both share one process group, so
    ``killpg`` would).  The caller's own pid is never signalled.
    """

    me = os.getpid()
    signalled: list[int] = []
    for level in reversed(_tree_levels(int(root))):
        for pid in level:
            if pid == me:
                continue
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                continue
            except PermissionError:
                continue
            signalled.append(pid)
    return signalled
