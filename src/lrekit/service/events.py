"""Run events (``events.jsonl``), the event sink, and the stdout banner bridge.

Implements plan §1.6 "Events".  The worker appends one JSON object per line
to ``<run_dir>/events.jsonl`` and flushes each line::

    {"run_id": ..., "seq": 7, "ts": "2026-12-12T15:30:12.123456Z",
     "type": "stage_started", "stage": "S05.contour", "payload": {...}}

Before stage extraction (M4), the runner is not instrumented.  The
:class:`BannerBridge` turns its stdout into events instead: every line goes to
``log.txt`` and becomes a ``log`` event, and lines matching
:data:`BANNER_STAGE_MAP` also move the current stage.  No print in the runner
is edited (plan §3 Step 1, "zero runner edits").

Runner facts the map relies on (391385c):

* banners are ``print("\\n" + cyan("▸ " + bold(title)) + dim(note))``; the
  colour helpers emit ANSI codes only when stdout is a TTY and ``NO_COLOR`` is
  unset, so a worker writing to a pipe or file gets plain ``▸ Title  (note)``.
  The bridge still strips ANSI before matching;
* six stages have no ``▸`` banner and are recognised by a distinctive
  progress line instead (``wall stress``, ``Throttle map``, ``wrote pintle/
  package``, ``wrote N injector diagnostic PNGs``, ``wall STL:``, ``wrote
  engine_assembly.step``);
* S03.thermo prints nothing before "▸ Build plan" on success and fails only
  through ``argparse.error`` (stderr ``... error: <msg>``, exit status 2), so
  :data:`ERROR_STAGE_HINTS` attributes those failures;
* the logo (``print_banner``) is suppressed by ``--no-banner``, which all four
  parity argfiles pass.

Cancellation at a boundary needs no runner edit either: the bridge replaces
``sys.stdout``, so every banner reaches :meth:`BannerBridge.write` inside the
runner's own ``print`` call, on the main thread.  Right after it emits the new
``stage_started`` the bridge calls ``CancelToken.check(stage)``, and the
resulting :class:`~lrekit.service.cancel.CancelledError` propagates out of
that ``print`` into the runner (``BaseException``: no ``except Exception``
stops it).

Standard library only.
"""

from __future__ import annotations

import codecs
import collections
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, TextIO

from lrekit.service._io import (
    check_choice,
    check_document,
    check_timestamp,
    dataclass_to_dict,
    utc_now_iso,
)
from lrekit.service.cancel import critical_section, start_helper_thread
from lrekit.service.stage_ids import INITIAL_STAGE, LEGACY_STAGE_ORDER, STAGE_IDS, check_stage_id
from lrekit.service.store import MANIFEST_FILENAME

__all__ = [
    "ANSI_RE",
    "BANNER_STAGE_MAP",
    "BannerBridge",
    "ERROR_STAGE_HINTS",
    "EVENT_TYPES",
    "Event",
    "EventSink",
    "HEARTBEAT_INTERVAL_S",
    "MAX_LOG_EVENT_CHARS",
    "MAX_PARTIAL_LINE_CHARS",
    "NATIVE_POLL_S",
    "NATIVE_STDERR_FILENAME",
    "NATIVE_STDOUT_FILENAME",
    "TAIL_LINES",
    "match_banner",
    "match_error_hint",
    "read_events",
    "strip_ansi",
]

#: Event types of plan §1.6, plus ``run_finished``: the last event of every
#: run, emitted *after* the final manifest write (also on success, where §1.6
#: had no terminal event, and on early exits that never reach S14).  A client
#: that sees it can read a terminal ``manifest.json``; the SSE stream closes on it.
EVENT_TYPES: tuple[str, ...] = (
    "stage_started", "stage_finished", "gate", "warning", "artifact", "log",
    "heartbeat", "cancel_requested", "cancelled", "failed", "run_finished",
)

#: Payload keys each type must carry (others are allowed).
_REQUIRED_PAYLOAD: dict[str, tuple[str, ...]] = {
    "stage_started": (),
    "stage_finished": ("status",),
    "gate": ("name", "value", "limit", "passed"),
    "warning": ("message",),
    "artifact": ("path", "role"),
    "log": ("stream", "line"),
    "heartbeat": (),
    "cancel_requested": ("hard",),
    "cancelled": (),
    "failed": ("error",),
    "run_finished": ("run_status", "verdict", "package_status"),
}
#: Types that are about one stage and must name it.
_STAGE_TYPES = frozenset({"stage_started", "stage_finished"})
#: Types the sink fsyncs: the ones a finaliser or a client must not lose.
_FSYNC_TYPES = frozenset({"stage_started", "stage_finished", "failed", "cancelled", "run_finished"})

#: Heartbeat period of plan §1.6.
HEARTBEAT_INTERVAL_S = 10.0

#: ``log`` event lines longer than this are cut (``log.txt`` keeps them whole),
#: so one giant ``repr`` cannot bloat ``events.jsonl`` or the SSE stream.
MAX_LOG_EVENT_CHARS = 16_384
#: A partial line (no terminator yet) longer than this is emitted as a line.
MAX_PARTIAL_LINE_CHARS = 65_536
#: Lines the bridge keeps for ``legacy.failure_message``.
TAIL_LINES = 50
#: Native output (fds 1/2 written by XLA, OCCT, child processes) is captured
#: in these files in the run directory and tailed into ``log.txt`` + events.
NATIVE_STDOUT_FILENAME = "native.stdout.log"
NATIVE_STDERR_FILENAME = "native.stderr.log"
#: Tail interval for the native capture files.
NATIVE_POLL_S = 0.1


@dataclass(frozen=True)
class Event:
    """One line of ``events.jsonl`` (plan §1.6).

    ``seq`` starts at 1 and increases by one per event within a run, so
    ``events(run_id, since_seq=n)`` means "every event with ``seq > n``".
    ``stage`` is required for ``stage_started``/``stage_finished`` and
    optional otherwise.  ``payload`` keys per type:

    * ``stage_finished``: ``status`` (a ``record.STAGE_STATUSES`` value),
      optional ``error``, ``source`` (``stage``/``legacy_split``), and one
      of ``provisional: true`` (the banner bridge's guess when the next
      banner appears) or ``corrective: true`` (the supervisor's final word
      after the split, emitted when it differs from what the bridge said
      or the bridge said nothing);
    * ``gate``: ``name``, ``value``, ``limit``, ``passed``;
    * ``warning``: ``message``;  ``artifact``: ``path``, ``role`` (+ record);
    * ``log``: ``stream`` (``stdout``/``stderr``), ``line`` (ANSI stripped);
    * ``heartbeat``: optional ``rss_mb``, ``cpu_s`` (best effort: the job
      host's heartbeat thread stalls while the main thread holds the GIL in
      a long native call, so liveness comes from pid checks, not heartbeats);
    * ``cancel_requested``: ``hard``, optional ``reason``, ``trigger``;
    * ``failed``: ``error``;  ``cancelled``: optional ``reason``;
    * ``run_finished``: ``run_status``, ``verdict`` (may be ``null``),
      ``package_status`` -- copied from the final manifest.

    Ordering at the end of a run (supervisor): corrective ``stage_finished``
    and ``artifact`` events, then the final manifest write, then ``failed``
    or ``cancelled`` (when applicable), then ``run_finished``.  Nothing is
    appended after ``run_finished``.
    """

    run_id: str
    seq: int
    ts: str
    type: str
    stage: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("Event.run_id must be a non-empty string")
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise ValueError(f"Event.seq must be an int >= 1, got {self.seq!r}")
        check_timestamp(self.ts, "Event.ts")
        if self.ts is None:
            raise ValueError("Event.ts is required")
        check_choice(self.type, EVENT_TYPES, "Event.type")
        if self.stage is not None:
            check_stage_id(self.stage)
        elif self.type in _STAGE_TYPES:
            raise ValueError(f"a {self.type} event must name its stage")
        if not isinstance(self.payload, Mapping):
            raise ValueError("Event.payload must be a mapping")
        payload = dict(self.payload)
        missing = [k for k in _REQUIRED_PAYLOAD[self.type] if k not in payload]
        if missing:
            raise ValueError(f"{self.type} event payload is missing {missing}")
        if self.type == "log":
            check_choice(payload["stream"], ("stdout", "stderr"), "log payload stream")
        object.__setattr__(self, "payload", payload)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    def to_json_line(self) -> str:
        """Compact single-line JSON plus ``\\n``; NaN/inf refused."""

        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Event:
        return cls(**check_document(cls, doc))

    @classmethod
    def from_json_line(cls, line: str) -> Event:
        """Parse one ``events.jsonl`` line (``ValueError`` if malformed)."""

        try:
            doc = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed event line: {exc}") from exc
        return cls.from_dict(doc)


# --------------------------------------------------------------------------- #
# Banner map                                                                    #
# --------------------------------------------------------------------------- #

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(line: str) -> str:
    """Remove ANSI escape sequences and a trailing CR/LF."""

    return ANSI_RE.sub("", line).rstrip("\r\n")


#: Regex (matched with ``re.search`` on an ANSI-stripped stdout line) -> stage
#: id.  Ordered; first match wins.  ``^▸ Injector interface`` precedes
#: ``^▸ Injector`` so the interface banner is not taken for the injector.
#: Progress-line patterns (indented) stand in for stages that print no banner.
BANNER_STAGE_MAP: dict[str, str] = {
    r"^\s*██╗.*\bLREKit\s*$": "S02.resolve",                     # logo, absent with --no-banner
    r"^▸ Build plan\b": "S02.resolve",                           # 4364, printed after thermo
    r"^▸ Performance\b": "S04.performance",                      # 4441
    r"^▸ Constructing contour\b": "S05.contour",                 # 4467
    r"^▸ (MOC construction|Flow field|Animation)\b": "S12.contour_figures",  # 5117/5151/5176
    r"^▸ Sizing (wall \+ channels|channels)\b": "S07.wall_sizing",          # 5207/5388
    r"^▸ Cooling analysis\b": "S07.cooling",                     # 5435
    r"^\s+wall stress \d": "S07.structural",                    # 5615 (no banner)
    r"^▸ Injector interface\b": "S10.interface",                 # 6668
    r"^▸ Injector\b": "S08.injector",                            # 5659
    r"^▸ Electric pump\b": "S09.pump",                           # 6233
    r"^\s+(Throttle map\b|requested throttle map is not reachable)": "S09.throttle_map",  # 6478/6526
    (r"^\s+(wrote pintle/ package|pintle package: |pintle diagnostic package skipped"
     r"|requested pintle CAD package failed)"): "S11.injector_package",    # 6563-6583
    r"^\s+(wrote \d+ injector diagnostic PNGs|injector figures skipped)": "S12.injector_figures",
    r"^\s+(wall thickness is a uniform reference input|wall STL: )": "S11.wall_cad",  # 6709/6721
    r"^▸ Regen geometry\b": "S11.regen_cad",                     # 6907
    r"^\s+(wrote engine_assembly\.step|engine assembly: )": "S11.assembly",  # 6970/6975
    r"^▸ Done\b": "S14.summary",                                 # 6986, after summary.json
}

#: Regex (``re.search`` on ANSI-stripped stdout *or* stderr lines) -> stage
#: id, used only to attribute a failure whose last banner points elsewhere.
#: argparse errors render as ``<prog>: error: <message>`` on stderr.
#: The bridge keeps the *last* matching line, nearest the exit.  Needed where
#: the last banner is not the failing stage: the injector gate is checked
#: after the electric-pump block (6378 then 6386), so with ``--electric-pump``
#: an injector failure arrives while S09.pump is the current stage.
ERROR_STAGE_HINTS: dict[str, str] = {
    r"error: physical-release evidence rejected": "S02.resolve",
    (r"error: (--gamma cannot override|--target-thrust|could not resolve propellant"
     r"|frozen-variable-cp requires|frozen gas table rejected|nozzle expansion rejected"
     r"|--spray-cstar-coupling with --regen)"): "S03.thermo",
    r"(contour failed the export gate|thrust-chamber geometry gates failed"
    r"|chamber geometry rejected: )": "S05.contour",
    r"injector (gates FAILED|rejected: )": "S08.injector",
    r"(electric pump gates FAILED|requested pump CAD package failed)": "S09.pump",
    r"requested throttle map is not reachable": "S09.throttle_map",
    r"requested pintle CAD package failed": "S11.injector_package",
    r"requested engine assembly failed a required placement/export gate": "S11.assembly",
    r"(Cooling-aware |Jacket )?CAD export failed: ": "S11.wall_cad",
}

_COMPILED_BANNERS = tuple((re.compile(p), s) for p, s in BANNER_STAGE_MAP.items())
_COMPILED_HINTS = tuple((re.compile(p), s) for p, s in ERROR_STAGE_HINTS.items())


def match_banner(line: str) -> str | None:
    """Stage id whose banner/progress pattern matches *line*, else ``None``."""

    text = strip_ansi(line)
    for pattern, stage in _COMPILED_BANNERS:
        if pattern.search(text):
            return stage
    return None


def match_error_hint(line: str) -> str | None:
    """Stage id an error line points at (:data:`ERROR_STAGE_HINTS`), else ``None``."""

    text = strip_ansi(line)
    for pattern, stage in _COMPILED_HINTS:
        if pattern.search(text):
            return stage
    return None


def _check_maps() -> None:  # pragma: no cover - import-time self check
    bad = sorted((set(BANNER_STAGE_MAP.values()) | set(ERROR_STAGE_HINTS.values())) - STAGE_IDS)
    if bad:
        raise RuntimeError(f"banner maps name unregistered stages: {bad}")


_check_maps()


# --------------------------------------------------------------------------- #
# Event sink                                                                    #
# --------------------------------------------------------------------------- #

def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _read_all(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _last_seq(data: bytes) -> int:
    """Highest ``seq`` of the last parseable line of *data* (0 if none)."""

    for raw in reversed(data.split(b"\n")):
        if not raw.strip():
            continue
        try:
            seq = json.loads(raw).get("seq")
        except (ValueError, AttributeError):
            continue
        if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 1:
            return seq
    return 0


def _resource_payload() -> dict[str, Any]:
    """Best-effort ``heartbeat`` payload: CPU seconds and memory of this process."""

    payload: dict[str, Any] = {}
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        payload["cpu_s"] = round(usage.ru_utime + usage.ru_stime, 3)
        # ru_maxrss is bytes on macOS, KiB on Linux; it is the *peak* RSS.
        peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        payload["peak_rss_mb"] = round(peak / 2**20, 1)
    except (ImportError, OSError, ValueError):  # pragma: no cover - non-POSIX
        pass
    try:  # current RSS where it is cheap (Linux); macOS has no stdlib reader
        with open("/proc/self/statm", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        payload["rss_mb"] = round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, IndexError):
        pass
    return payload


class EventSink:
    """Append-only writer of ``<run_dir>/events.jsonl`` (plan §1.6).

    Constructor: ``EventSink(path, run_id, *, start_seq=None)``.  Opens (and
    creates) the file at once.  When *start_seq* is ``None`` the sink
    continues after the last valid ``seq`` already in the file (a later
    writer never reuses a number); otherwise *start_seq* is the ``seq`` of
    the first event it emits, and it must exceed the file's last ``seq``
    (``ValueError``).  A torn final line (a writer killed mid-write: the
    file does not end in ``\\n``) is **truncated away** here, before the
    first append; otherwise the next line would be glued onto the fragment
    and corrupt the log.  No reader has consumed a torn line
    (``read_events`` never yields one), so truncating it loses nothing that
    was published.

    Writers (``store`` module docstring): the job host while it runs; the
    supervisor only after the job host has exited; the API only for a run
    with no live worker, while holding ``_io.locked(<run_dir>/.lock)``.
    Never two processes at once, so per-process locking suffices.

    Methods:

    * ``emit(type, *, stage=None, payload=None) -> Event`` -- build an
      :class:`Event` with the next ``seq`` and ``ts = _io.utc_now_iso()``,
      append ``event.to_json_line()`` with one ``os.write`` on an
      ``O_APPEND`` descriptor (unbuffered: the line is visible to readers
      when ``emit`` returns), ``os.fsync`` for ``stage_*``/``failed``/
      ``cancelled``/``run_finished``, and return it.  Thread-safe within the
      process (the heartbeat, native-tail and cancel-watcher threads emit
      too) and protected by ``cancel.critical_section`` against the job
      host's asynchronous cancel.  The ``seq`` is taken before the write, so
      an interrupted write can leave a gap but never a duplicate.  Never
      called from a signal handler.  Raises ``ValueError`` for an invalid
      event (or a closed sink) before anything is written.
    * ``heartbeat_forever(stop, interval=HEARTBEAT_INTERVAL_S, *, stage=None)``
      -- emit ``heartbeat`` every *interval* seconds until the
      ``threading.Event`` *stop* is set.  Payload: ``cpu_s`` and
      ``peak_rss_mb`` from ``resource.getrusage`` (peak, not current), plus
      ``rss_mb`` where it is cheap (Linux ``/proc``).  *stage* is an optional
      callable naming the current stage for the event.  Write errors are
      ignored (a heartbeat is best effort); returns once the sink is closed.
    * ``last_seq`` property; ``close()``; context manager.

    Side effects: creates/appends (and possibly truncates a torn tail of)
    the file only.  Errors: ``OSError`` from the filesystem propagates.
    """

    def __init__(self, path: Path, run_id: str, *, start_seq: int | None = None) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("EventSink.run_id must be a non-empty string")
        if start_seq is not None and (isinstance(start_seq, bool) or not isinstance(start_seq, int)
                                      or start_seq < 1):
            raise ValueError(f"EventSink.start_seq must be an int >= 1, got {start_seq!r}")
        self.path = Path(path)
        self.run_id = run_id
        self._lock = threading.Lock()
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o666)
        try:
            data = _read_all(fd)
            if data and not data.endswith(b"\n"):
                cut = data.rfind(b"\n") + 1
                os.ftruncate(fd, cut)
                data = data[:cut]
            existing = _last_seq(data)
            if start_seq is not None and start_seq <= existing:
                raise ValueError(f"start_seq {start_seq} would reuse a seq: {self.path} "
                                 f"already ends at seq {existing}")
        except BaseException:
            os.close(fd)
            raise
        self._fd: int | None = fd
        self._seq = existing if start_seq is None else start_seq - 1

    @property
    def last_seq(self) -> int:
        """``seq`` of the last event in the file (0 for an empty log)."""

        return self._seq

    @property
    def closed(self) -> bool:
        return self._fd is None

    def emit(self, type: str, *, stage: str | None = None,
             payload: Mapping[str, Any] | None = None) -> Event:
        with critical_section():
            with self._lock:
                if self._fd is None:
                    raise ValueError(f"EventSink for {self.path} is closed")
                seq = self._seq + 1
                event = Event(self.run_id, seq, utc_now_iso(), type, stage,
                              dict(payload) if payload is not None else {})
                data = event.to_json_line().encode("utf-8")
                self._seq = seq
                _write_all(self._fd, data)
                if type in _FSYNC_TYPES:
                    os.fsync(self._fd)
        return event

    def heartbeat_forever(self, stop: threading.Event, interval: float = HEARTBEAT_INTERVAL_S, *,
                          stage: Callable[[], str | None] | None = None) -> None:
        while not stop.wait(interval):
            if self._fd is None:
                return
            current = None
            if stage is not None:
                try:
                    current = stage()
                except Exception:  # noqa: BLE001 - best effort
                    current = None
            try:
                self.emit("heartbeat", stage=current, payload=_resource_payload())
            except (OSError, ValueError):
                if self._fd is None:
                    return

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> EventSink:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Banner bridge                                                                 #
# --------------------------------------------------------------------------- #

_EOL_RE = re.compile(r"\r\n|\n|\r")
_STREAMS = ("stdout", "stderr")


def _split_lines(buffer: str) -> tuple[list[str], str]:
    """Split *buffer* into complete lines and the unterminated rest.

    ``\\n`` and ``\\r\\n`` end a line.  A lone ``\\r`` is a carriage return:
    what follows overwrites the partial line (progress-bar redraws collapse
    to their final state).  A ``\\r`` at the very end stays in the rest until
    the next write shows whether a ``\\n`` follows.
    """

    lines: list[str] = []
    start = 0
    for match in _EOL_RE.finditer(buffer):
        if match.group() == "\r":
            if match.end() == len(buffer):
                break
            start = match.end()
            continue
        lines.append(buffer[start:match.start()])
        start = match.end()
    return lines, buffer[start:]


def _cap(text: str) -> str:
    if len(text) <= MAX_LOG_EVENT_CHARS:
        return text
    return text[:MAX_LOG_EVENT_CHARS] + f" …[{len(text) - MAX_LOG_EVENT_CHARS} chars truncated]"


def _libc_fflush() -> None:
    """Flush C stdio buffers (native ``printf`` output) before fds 1/2 move."""

    try:
        import ctypes

        ctypes.CDLL(None).fflush(None)
    except Exception:  # noqa: BLE001 - best effort; nothing to flush on failure
        pass


class _BridgeStream:
    """Text stream installed as ``sys.stdout``/``sys.stderr`` by :meth:`BannerBridge.attach`.

    ``write`` hands text to the bridge synchronously, in the calling thread,
    which is what lets a banner printed by the runner's main thread raise a
    cancel inside that ``print``.  ``isatty()`` is ``False`` (the runner then
    prints no colour and opens no interactive window).  After the bridge is
    detached, writes go to the stream the bridge replaced.
    """

    encoding = "utf-8"
    errors = "replace"
    line_buffering = True
    newlines = None

    def __init__(self, bridge: BannerBridge, stream: str, fd: int) -> None:
        self._bridge = bridge
        self._stream = stream
        self._fd = fd
        self.name = f"<lrekit bridge {stream}>"

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        fallback = self._bridge._fallback(self._stream)
        if fallback is not None:
            return fallback.write(text)
        return self._bridge.write(text, stream=self._stream)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        fallback = self._bridge._fallback(self._stream)
        if fallback is not None:
            fallback.flush()

    def isatty(self) -> bool:
        return False

    def reconfigure(self, **_kwargs: Any) -> None:
        """Accepted and ignored (the bridge is always UTF-8 and line-oriented)."""

    def fileno(self) -> int:
        return self._fd

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return False

    def close(self) -> None:  # closing sys.stdout must not close the bridge
        pass


class BannerBridge:
    """Redirect the legacy runner's stdout/stderr into ``log.txt`` + events (plan §1.6, §3 Step 1).

    Constructor: ``BannerBridge(sink, log_path, *, banner_map=BANNER_STAGE_MAP,
    initial_stage=INITIAL_STAGE, cancel=None, heartbeat_s=HEARTBEAT_INTERVAL_S,
    capture_fds=True, native_poll_s=NATIVE_POLL_S)``.

    * *cancel* -- a ``cancel.CancelToken`` (anything with ``check(stage)``)
      checked at every stage boundary on the main thread;
    * *heartbeat_s* -- period of the heartbeat thread started by
      :meth:`attach` (``None``: no heartbeat; the job host must then not
      start a second one);
    * *capture_fds* -- also capture native output on fds 1/2.

    Behaviour:

    * ``attach()`` / ``detach()`` (or ``with bridge:``) -- replace
      ``sys.stdout``/``sys.stderr`` with :class:`_BridgeStream` objects, so
      Python-level writes (every runner ``print``) reach :meth:`write`
      synchronously in the writing thread.  With *capture_fds*, ``os.dup2``
      fds 1 and 2 onto ``native.stdout.log``/``native.stderr.log`` in the
      log's directory and tail them from a helper thread every
      *native_poll_s*, so native output from XLA/OCCT and child processes
      reaches ``log.txt`` and events too.  Regular files, not pipes: a pipe
      fills up at 64 KiB, and a native call that holds the GIL while
      writing to a full pipe would deadlock against the reader thread that
      needs the GIL to drain it; a file never blocks, survives a crash of the
      job host (a ``faulthandler`` traceback stays readable), and drains
      deterministically at detach even if a child process still holds the
      fd.  Native lines can therefore arrive in ``log.txt`` up to
      *native_poll_s* after Python lines written later.  ``attach`` emits
      ``stage_started`` for *initial_stage* and starts the heartbeat.
      ``detach`` restores the streams and fds, drains the capture files,
      emits any unterminated last lines, stops the threads; idempotent, and
      must run in ``finally`` even when the runner raises or calls
      ``sys.exit``.  It never raises a ``CancelledError``.
    * ``write(text, *, stream="stdout", source="python") -> int`` -- buffer
      partial lines (per stream *and* source, so a native fragment never
      glues onto a Python one) and :meth:`feed` every complete line;
      ``\\n``/``\\r\\n`` end a line, a lone ``\\r`` overwrites the partial
      line.  A partial line longer than :data:`MAX_PARTIAL_LINE_CHARS` is
      emitted as it is.  Thread-safe.
    * ``feed(line, *, stream="stdout") -> list[Event]`` -- the pure core for
      one complete line (a trailing ``\\n``/``\\r\\n`` is dropped): write the
      raw line to ``log.txt`` (flushed per line); if it is a stdout line and
      the bridge's banner map returns a stage *later* than the current one
      in ``LEGACY_STAGE_ORDER``, emit ``stage_finished`` (``status=
      "succeeded"``, ``source="legacy_split"``, ``provisional: true``) for
      the current stage and ``stage_started`` (``source="legacy_split"``,
      ``banner``) for the new one; then emit a ``log`` event with the
      ANSI-stripped line (capped at :data:`MAX_LOG_EVENT_CHARS`) tagged with
      the now-current stage.  A banner never moves the stage backwards
      (repeated banners such as the second cooling plot inside S08 are
      logged only), and stderr lines never move it.  Lines on either stream
      matching ``match_error_hint`` replace the failure hint (the last one
      wins).
    * **cancel at a boundary**: after a :meth:`write`/:meth:`feed` call that
      moved the stage, and only on the main thread, the bridge calls
      ``cancel.check(new_stage)``.  Every line of that call is processed
      and logged first, so the log is complete up to the raise; the
      ``CancelledError`` then propagates out of the caller's ``print``.
    * ``current_stage`` -- last stage entered; ``stages_seen`` -- ordered
      tuple (the initial stage first once started); ``failure_hint`` --
      ``(stage, line)`` of the last hint, or ``None``; ``tail_lines`` -- the
      last :data:`TAIL_LINES` ``(stream, raw line)`` pairs of stdout *and*
      stderr in arrival order (``legacy.failure_message`` builds the failed
      stage's ``error`` from them: the runner prints its failure reasons to
      stdout, so a stderr-only tail would miss them); ``tail_error`` -- an
      exception that stopped the native tail thread, else ``None``.

    The bridge never decides the run outcome or a final stage status: its
    ``stage_finished`` events are provisional, ``legacy.split_stages``
    decides, and the supervisor emits corrections.
    """

    def __init__(self, sink: EventSink, log_path: Path, *,
                 banner_map: Mapping[str, str] = BANNER_STAGE_MAP,
                 initial_stage: str = INITIAL_STAGE,
                 cancel: Any = None,
                 heartbeat_s: float | None = HEARTBEAT_INTERVAL_S,
                 capture_fds: bool = True,
                 native_poll_s: float = NATIVE_POLL_S) -> None:
        check_stage_id(initial_stage)
        if heartbeat_s is not None and not heartbeat_s > 0:
            raise ValueError(f"heartbeat_s must be positive or None, got {heartbeat_s!r}")
        if not native_poll_s > 0:
            raise ValueError(f"native_poll_s must be positive, got {native_poll_s!r}")
        self._sink = sink
        self.log_path = Path(log_path)
        self._banners = tuple((re.compile(pattern), check_stage_id(stage))
                              for pattern, stage in banner_map.items())
        self._initial = initial_stage
        self._cancel = cancel
        self._cancel_thread = threading.main_thread()
        self._heartbeat_s = heartbeat_s
        self._capture_fds = capture_fds
        self._native_poll_s = float(native_poll_s)

        self._lock = threading.RLock()
        self._log: TextIO | None = None
        self._started = False
        self._current = initial_stage
        self._seen: list[str] = []
        self._hint: tuple[str, str] | None = None
        self._tail: collections.deque[tuple[str, str]] = collections.deque(maxlen=TAIL_LINES)
        self._pending: dict[tuple[str, str], str] = {}
        self._streams = {"stdout": _BridgeStream(self, "stdout", 1),
                         "stderr": _BridgeStream(self, "stderr", 2)}

        self._attached = False
        self._detached = False
        self._saved_streams: tuple[Any, Any] | None = None
        self._saved_fds: dict[int, int] = {}
        self._readers: dict[str, Any] = {}
        self._tail_stop: threading.Event | None = None
        self._tail_thread: threading.Thread | None = None
        self._heartbeat_stop: threading.Event | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self.tail_error: BaseException | None = None

    # ------------------------------------------------------------------ #
    # state                                                                #
    # ------------------------------------------------------------------ #

    @property
    def current_stage(self) -> str:
        return self._current

    @property
    def stages_seen(self) -> tuple[str, ...]:
        return tuple(self._seen)

    @property
    def failure_hint(self) -> tuple[str, str] | None:
        return self._hint

    @property
    def tail_lines(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(self._tail)

    def stream(self, name: str) -> _BridgeStream:
        """The text stream for ``"stdout"`` or ``"stderr"`` (usable without :meth:`attach`)."""

        check_choice(name, _STREAMS, "stream")
        return self._streams[name]

    def _fallback(self, stream: str) -> Any:
        """The replaced stream, once detached (late writes go there)."""

        if self._detached and self._saved_streams is not None:
            return self._saved_streams[0 if stream == "stdout" else 1]
        return None

    # ------------------------------------------------------------------ #
    # line processing                                                      #
    # ------------------------------------------------------------------ #

    def feed(self, line: str, *, stream: str = "stdout") -> list[Event]:
        check_choice(stream, _STREAMS, "stream")
        if line.endswith("\r\n"):
            line = line[:-2]
        elif line.endswith("\n"):
            line = line[:-1]
        with critical_section():
            with self._lock:
                events, boundary = self._process_line(line, stream)
        if boundary is not None:
            self._boundary_check(boundary)
        return events

    def write(self, text: str, *, stream: str = "stdout", source: str = "python") -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        check_choice(stream, _STREAMS, "stream")
        if not text:
            return 0
        boundary = None
        with critical_section():
            with self._lock:
                key = (stream, source)
                lines, rest = _split_lines(self._pending.get(key, "") + text)
                if len(rest) > MAX_PARTIAL_LINE_CHARS:
                    lines.append(rest)
                    rest = ""
                self._pending[key] = rest
                for line in lines:
                    _events, moved = self._process_line(line, stream)
                    if moved is not None:
                        boundary = moved
        if boundary is not None:
            self._boundary_check(boundary)
        return len(text)

    def flush_pending(self) -> list[Event]:
        """Emit every unterminated partial line as a line (no cancel check).

        Order: the order in which each (stream, source) pair first wrote.
        """

        events: list[Event] = []
        with critical_section():
            with self._lock:
                for (stream, _source), rest in list(self._pending.items()):
                    rest = rest.rstrip("\r")
                    if rest:
                        events.extend(self._process_line(rest, stream)[0])
                self._pending.clear()
        return events

    def _ensure_started(self) -> None:
        if not self._started:
            self._started = True
            self._seen.append(self._initial)
            self._sink.emit("stage_started", stage=self._initial,
                            payload={"source": "legacy_split", "initial": True})

    def _match_stage(self, text: str) -> str | None:
        for pattern, stage in self._banners:
            if pattern.search(text):
                return stage
        return None

    def _is_forward(self, stage: str) -> bool:
        if stage == self._current:
            return False
        if stage in LEGACY_STAGE_ORDER and self._current in LEGACY_STAGE_ORDER:
            return LEGACY_STAGE_ORDER.index(stage) > LEGACY_STAGE_ORDER.index(self._current)
        return stage not in self._seen

    def _write_log(self, raw: str) -> None:
        if self._log is None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "a", encoding="utf-8", errors="replace", newline="")
        self._log.write(raw + "\n")
        self._log.flush()

    def _process_line(self, raw: str, stream: str) -> tuple[list[Event], str | None]:
        """Log one line, move the stage on a forward banner.  Caller holds the lock."""

        self._ensure_started()
        text = strip_ansi(raw)
        self._write_log(raw)
        self._tail.append((stream, raw))
        events: list[Event] = []
        boundary = None
        if stream == "stdout":
            stage = self._match_stage(text)
            if stage is not None and self._is_forward(stage):
                events.append(self._sink.emit(
                    "stage_finished", stage=self._current,
                    payload={"status": "succeeded", "source": "legacy_split", "provisional": True}))
                events.append(self._sink.emit(
                    "stage_started", stage=stage,
                    payload={"source": "legacy_split", "banner": _cap(text.strip())}))
                self._current = stage
                if stage not in self._seen:
                    self._seen.append(stage)
                boundary = stage
        hint = match_error_hint(text)
        if hint is not None:
            self._hint = (hint, text.strip())
        events.append(self._sink.emit("log", stage=self._current,
                                      payload={"stream": stream, "line": _cap(text)}))
        return events, boundary

    def _boundary_check(self, stage: str) -> None:
        if self._cancel is None or threading.current_thread() is not self._cancel_thread:
            return
        self._cancel.check(stage)

    # ------------------------------------------------------------------ #
    # redirection                                                          #
    # ------------------------------------------------------------------ #

    def attach(self) -> BannerBridge:
        if self._attached or self._detached:
            raise RuntimeError("a BannerBridge attaches once")
        self._attached = True
        try:
            with self._lock:
                self._ensure_started()
            saved = (sys.stdout, sys.stderr)
            for handle in saved:
                try:
                    handle.flush()
                except (AttributeError, OSError, ValueError):
                    pass
            if self._capture_fds:
                self._capture_native()
            self._saved_streams = saved
            sys.stdout, sys.stderr = self._streams["stdout"], self._streams["stderr"]
            if self._heartbeat_s is not None:
                self._heartbeat_stop = threading.Event()
                self._heartbeat_thread = start_helper_thread(
                    self._sink.heartbeat_forever, name="lrekit-heartbeat",
                    args=(self._heartbeat_stop, self._heartbeat_s),
                    kwargs={"stage": lambda: self._current})
        except BaseException:
            self.detach()
            raise
        return self

    def _capture_native(self) -> None:
        _libc_fflush()
        directory = self.log_path.parent
        directory.mkdir(parents=True, exist_ok=True)
        for fd, stream, name in ((1, "stdout", NATIVE_STDOUT_FILENAME),
                                 (2, "stderr", NATIVE_STDERR_FILENAME)):
            path = directory / name
            target = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o666)
            try:
                self._readers[stream] = open(path, "rb")
                self._saved_fds[fd] = os.dup(fd)
                os.dup2(target, fd)
            finally:
                os.close(target)
        self._tail_stop = threading.Event()
        self._tail_thread = start_helper_thread(self._tail_native, name="lrekit-bridge-native")

    def _tail_native(self) -> None:
        decoders = {stream: codecs.getincrementaldecoder("utf-8")(errors="replace")
                    for stream in self._readers}
        stop = self._tail_stop
        try:
            while True:
                final = stop is None or stop.is_set()
                for stream, reader in self._readers.items():
                    data = reader.read()
                    text = decoders[stream].decode(data or b"", final=final)
                    if text:
                        self.write(text, stream=stream, source="native")
                if final:
                    return
                stop.wait(self._native_poll_s)
        except Exception as exc:  # noqa: BLE001 - reported via tail_error, never kills the job
            self.tail_error = exc

    def detach(self) -> None:
        if self._detached or not self._attached:
            return
        errors: list[BaseException] = []

        def step(action: Callable[[], None]) -> None:
            try:
                action()
            except Exception as exc:  # noqa: BLE001 - finish every step, re-raise the first
                errors.append(exc)

        def restore_streams() -> None:
            if self._saved_streams is not None:
                sys.stdout, sys.stderr = self._saved_streams

        def restore_fds() -> None:
            if self._saved_fds:
                _libc_fflush()
            while self._saved_fds:
                fd, saved = self._saved_fds.popitem()
                try:
                    os.dup2(saved, fd)
                finally:
                    os.close(saved)

        def stop_tail() -> None:
            if self._tail_thread is not None:
                assert self._tail_stop is not None
                self._tail_stop.set()
                self._tail_thread.join(timeout=10.0)
                self._tail_thread = None
            while self._readers:
                self._readers.popitem()[1].close()

        def stop_heartbeat() -> None:
            if self._heartbeat_thread is not None:
                assert self._heartbeat_stop is not None
                self._heartbeat_stop.set()
                self._heartbeat_thread.join(timeout=5.0)
                self._heartbeat_thread = None

        def flush_partial_lines() -> None:
            self.flush_pending()

        def close_log() -> None:
            with self._lock:
                if self._log is not None:
                    self._log.close()
                    self._log = None

        # Order matters: Python streams and fds first (nothing new reaches the
        # capture files), then the final drain of the native tail, then the
        # unterminated last lines, then the log.
        step(restore_streams)
        step(restore_fds)
        step(stop_tail)
        step(stop_heartbeat)
        step(flush_partial_lines)
        step(close_log)
        self._detached = True
        if errors:
            raise errors[0]

    def __enter__(self) -> BannerBridge:
        return self.attach()

    def __exit__(self, *exc: Any) -> None:
        self.detach()


# --------------------------------------------------------------------------- #
# Reader                                                                        #
# --------------------------------------------------------------------------- #

def _manifest_terminal(path: Path) -> bool:
    from lrekit.service.record import TERMINAL_RUN_STATUSES

    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("run_status") in TERMINAL_RUN_STATUSES


def read_events(path: Path, since_seq: int = 0, *, follow: bool = False,
                poll_s: float = 0.25, drain_grace_s: float = 2.0) -> Iterator[Event]:
    """Yield events with ``seq > since_seq`` from an ``events.jsonl`` file.

    Inputs: the file path, the last sequence number the caller already has,
    and *follow* (tail the file like ``tail -f``).  Following stops after
    a ``run_finished`` event (yielded when its ``seq > since_seq``; nothing
    follows it), or -- for a run finalised without one (the API's
    lost-worker path writes it too, but a crash can intervene) -- once
    ``<path.parent>/manifest.json`` is terminal *and* no new complete line
    has arrived for *drain_grace_s* seconds (the supervisor appends
    ``failed``/``cancelled`` and ``run_finished`` just *after* the final
    manifest write, so a single empty poll is not enough).  It never stops
    on ``failed``/``cancelled`` alone (they precede ``run_finished``) nor on
    any ``stage_finished`` (early-exit runs never reach S14, and artifact
    events follow it).  A missing file is waited for under the same rule.
    *poll_s* is the tail interval.

    Output: :class:`Event` objects in file order.  A torn final line is not
    yielded until it is complete; reading always restarts at the start of
    the unfinished line, so a writer that truncates a torn tail away and
    appends after it (``EventSink``) is followed correctly.  Any other
    malformed line (bad JSON, an invalid event, a blank line) raises
    ``ValueError`` naming the file and line number (a corrupt log is
    reported, not skipped).  A missing file yields nothing when not
    following.

    Side effects: none (read-only).  Implements plan §1.2 ``events()`` and
    the SSE tail the API pushes to the browser.
    """

    path = Path(path)
    manifest_path = path.parent / MANIFEST_FILENAME
    line_start = 0  # byte offset of the first line not yet consumed
    line_no = 0
    last_progress = time.monotonic()
    handle = None
    try:
        while True:
            if handle is None:
                try:
                    handle = open(path, "rb")
                except FileNotFoundError:
                    if not follow:
                        return
            progressed = False
            if handle is not None:
                handle.seek(line_start)
                data = handle.read()
                end = data.rfind(b"\n") + 1
                for raw in data[:end].split(b"\n")[:-1]:
                    line_no += 1
                    line_start += len(raw) + 1
                    progressed = True
                    try:
                        event = Event.from_json_line(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError, TypeError) as exc:
                        raise ValueError(f"{path}:{line_no}: malformed event line: {exc}") from exc
                    if event.seq > since_seq:
                        yield event
                    if follow and event.type == "run_finished":
                        return
            if not follow:
                return
            now = time.monotonic()
            if progressed:
                last_progress = now
            elif now - last_progress >= drain_grace_s and _manifest_terminal(manifest_path):
                return
            time.sleep(poll_s)
    finally:
        if handle is not None:
            handle.close()
