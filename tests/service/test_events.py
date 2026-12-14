"""EventSink, read_events and the BannerBridge (IBR-50, plan §1.6, §3 Step 1).

Synthetic writes only: no runner, no JAX.  The fd-level redirection runs in a
child process so it cannot disturb pytest's own capture.  Timing bounds are
generous because other agents share this machine.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import lrekit
from lrekit.service import cancel as cancel_module
from lrekit.service._io import check_timestamp
from lrekit.service.cancel import CancelToken, CancelledError
from lrekit.service.events import (
    MAX_LOG_EVENT_CHARS,
    MAX_PARTIAL_LINE_CHARS,
    NATIVE_STDOUT_FILENAME,
    TAIL_LINES,
    BannerBridge,
    Event,
    EventSink,
    read_events,
)
from lrekit.service.stage_ids import LEGACY_STAGE_ORDER

SRC = Path(lrekit.__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def restore_signals():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        if handler is not None:
            signal.signal(sig, handler)
    cancel_module._DEFERRAL.depth = 0
    cancel_module._DEFERRAL.pending = None


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _bridge(tmp_path: Path, **kwargs) -> tuple[EventSink, BannerBridge]:
    sink = EventSink(tmp_path / "events.jsonl", "r1")
    kwargs.setdefault("heartbeat_s", None)
    kwargs.setdefault("capture_fds", False)
    return sink, BannerBridge(sink, tmp_path / "log.txt", **kwargs)


def _kinds(events) -> list[tuple]:
    return [(e.type, e.stage) for e in events if e.type != "log"]


# --------------------------------------------------------------------------- #
# EventSink                                                                     #
# --------------------------------------------------------------------------- #

def test_sink_appends_one_visible_line_per_event(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventSink(path, "r1") as sink:
        first = sink.emit("stage_started", stage="S05.contour")
        assert len(_lines(path)) == 1  # visible before close: flushed per line
        sink.emit("log", stage="S05.contour", payload={"stream": "stdout", "line": "ω ✓"})
        sink.emit("gate", payload={"name": "eps", "value": 5.0, "limit": 4.0, "passed": True})
        assert sink.last_seq == 3
    docs = _lines(path)
    assert [d["seq"] for d in docs] == [1, 2, 3]
    assert [set(d) for d in docs] == [{"run_id", "seq", "ts", "type", "stage", "payload"}] * 3
    assert docs[1]["payload"]["line"] == "ω ✓"
    for doc in docs:
        check_timestamp(doc["ts"], "ts")
        assert doc["ts"].endswith("Z")
    assert Event.from_dict(docs[0]) == first


def test_sink_refuses_an_invalid_event_before_writing(tmp_path):
    path = tmp_path / "events.jsonl"
    sink = EventSink(path, "r1")
    with pytest.raises(ValueError):
        sink.emit("gate", payload={"name": "x"})
    with pytest.raises(ValueError):
        sink.emit("stage_started")
    with pytest.raises(ValueError):
        sink.emit("warning", payload={"message": float("nan")})
    assert path.read_text(encoding="utf-8") == "" and sink.last_seq == 0
    assert sink.emit("heartbeat").seq == 1  # no gap after refusals
    sink.close()
    with pytest.raises(ValueError, match="closed"):
        sink.emit("heartbeat")


def test_sink_continues_after_the_last_seq_and_truncates_a_torn_tail(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventSink(path, "r1") as sink:
        sink.emit("stage_started", stage="S02.resolve")
        sink.emit("heartbeat")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id":"r1","seq":3,"ts":"2026-')  # writer killed mid-line
    sink = EventSink(path, "r1")
    assert sink.last_seq == 2
    assert sink.emit("failed", payload={"error": "job host killed"}).seq == 3
    sink.close()
    assert [d["seq"] for d in _lines(path)] == [1, 2, 3]
    assert [e.type for e in read_events(path)] == ["stage_started", "heartbeat", "failed"]


def test_sink_start_seq(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventSink(path, "r1", start_seq=10) as sink:
        assert sink.emit("heartbeat").seq == 10
    with pytest.raises(ValueError, match="reuse"):
        EventSink(path, "r1", start_seq=10)
    with pytest.raises(ValueError):
        EventSink(path, "r1", start_seq=0)
    with EventSink(path, "r1", start_seq=11) as sink:
        assert sink.emit("heartbeat").seq == 11


def test_sink_is_thread_safe(tmp_path):
    path = tmp_path / "events.jsonl"
    sink = EventSink(path, "r1")
    barrier = threading.Barrier(8)

    def writer(index: int) -> None:
        barrier.wait()
        for i in range(250):
            sink.emit("log", payload={"stream": "stdout", "line": f"t{index} line {i} " + "x" * 200})

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    sink.close()
    seqs = [e.seq for e in read_events(path)]  # every line parses: no interleaving
    assert seqs == list(range(1, 2001))


def test_heartbeat_forever(tmp_path):
    path = tmp_path / "events.jsonl"
    sink = EventSink(path, "r1")
    stop = threading.Event()
    thread = threading.Thread(target=sink.heartbeat_forever, args=(stop, 0.03),
                              kwargs={"stage": lambda: "S07.cooling"})
    thread.start()
    time.sleep(0.3)
    stop.set()
    thread.join(timeout=5)
    sink.close()
    beats = list(read_events(path))
    assert len(beats) >= 2 and {e.type for e in beats} == {"heartbeat"}
    assert all(e.stage == "S07.cooling" for e in beats)
    assert {"cpu_s", "peak_rss_mb"} <= set(beats[0].payload)


# --------------------------------------------------------------------------- #
# read_events                                                                   #
# --------------------------------------------------------------------------- #

def _write_events(path: Path, count: int, *, run_finished: bool = False) -> None:
    with EventSink(path, "r1") as sink:
        sink.emit("stage_started", stage="S02.resolve")
        for i in range(count - 1 - run_finished):
            sink.emit("log", stage="S02.resolve", payload={"stream": "stdout", "line": str(i)})
        if run_finished:
            sink.emit("run_finished", payload={"run_status": "succeeded", "verdict": None,
                                               "package_status": "complete"})


def test_read_events_since_seq_and_missing_file(tmp_path):
    path = tmp_path / "events.jsonl"
    assert list(read_events(path)) == []
    _write_events(path, 5)
    assert [e.seq for e in read_events(path)] == [1, 2, 3, 4, 5]
    assert [e.seq for e in read_events(path, since_seq=3)] == [4, 5]


def test_read_events_holds_back_a_torn_line_and_reports_corruption(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_events(path, 2)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id":"r1","seq":3')
    assert [e.seq for e in read_events(path)] == [1, 2]
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0] + "\n{not json}\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"events\.jsonl:2:"):
        list(read_events(path))
    path.write_text(lines[0] + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        list(read_events(path))


def test_follow_stops_on_run_finished_and_completes_torn_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    path.touch()
    sink = EventSink(path, "r1")
    final = Event("r1", 3, "2026-12-12T15:30:12.000000Z", "run_finished", None,
                  {"run_status": "failed", "verdict": None, "package_status": "partial"})

    def writer() -> None:
        sink.emit("stage_started", stage="S02.resolve")
        time.sleep(0.1)
        sink.emit("failed", payload={"error": "boom"})
        line = final.to_json_line()
        with path.open("a", encoding="utf-8") as handle:  # a slow writer: two halves
            handle.write(line[:20])
            handle.flush()
            time.sleep(0.15)
            handle.write(line[20:])

    thread = threading.Thread(target=writer)
    started = time.monotonic()
    thread.start()
    got = list(read_events(path, follow=True, poll_s=0.02, drain_grace_s=0.2))
    thread.join()
    sink.close()
    assert [e.type for e in got] == ["stage_started", "failed", "run_finished"]
    assert time.monotonic() - started < 5.0


def test_follow_stops_on_a_terminal_manifest_after_the_drain_grace(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_events(path, 3)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"run_status": "running"}), encoding="utf-8")
    got: list[Event] = []
    done = threading.Event()

    def reader() -> None:
        got.extend(read_events(path, follow=True, poll_s=0.02, drain_grace_s=0.2))
        done.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    time.sleep(0.5)
    assert not done.is_set()  # running manifest: keep following past the grace
    with EventSink(path, "r1") as sink:
        sink.emit("heartbeat")
    manifest.write_text(json.dumps({"run_status": "failed"}), encoding="utf-8")
    assert done.wait(5.0)
    assert [e.seq for e in got] == [1, 2, 3, 4]


def test_follow_survives_truncation_of_a_torn_tail(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_events(path, 2)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id":"r1","seq":3,"ts":"2026-12-12T15:30:12')  # job host SIGKILLed
    got: list[Event] = []
    thread = threading.Thread(
        target=lambda: got.extend(read_events(path, follow=True, poll_s=0.02, drain_grace_s=0.2)),
        daemon=True)
    thread.start()
    time.sleep(0.2)  # the reader has seen the fragment
    with EventSink(path, "r1") as sink:  # the supervisor truncates it and appends
        sink.emit("failed", payload={"error": "job host killed by signal 9"})
        sink.emit("run_finished", payload={"run_status": "failed", "verdict": None,
                                           "package_status": "partial"})
    thread.join(timeout=5)
    assert [(e.seq, e.type) for e in got] == [(1, "stage_started"), (2, "log"), (3, "failed"),
                                              (4, "run_finished")]


# --------------------------------------------------------------------------- #
# BannerBridge: line processing                                                 #
# --------------------------------------------------------------------------- #

RUNNER_LIKE = [
    ("stdout", "Thermochemistry... (no banner before Build plan)"),
    ("stdout", "\n"),
    ("stdout", "\033[36m▸ \033[1mBuild plan\033[0m\033[2m  (13 kN)\033[0m"),
    ("stdout", "▸ Performance  (LOX/RP-1)"),
    ("stdout", "    Isp 310 s"),
    ("stdout", "▸ Constructing contour  (rao-bvp, jax)"),
    ("stderr", "▸ Injector  (a warning that merely looks like a banner)"),
    ("stdout", "▸ Cooling analysis  (Bartz + Sieder-Tate)"),
    ("stdout", "    wall stress 312 MPa  (yield 400 MPa)"),
    ("stdout", "▸ Injector  (pintle)"),
    ("stdout", "▸ Cooling analysis  (spray c* coupling re-run inside S08)"),
    ("stdout", "▸ Done  →  /store/runs/r1/out/"),
]


def test_feed_logs_every_line_and_moves_the_stage_forward_only(tmp_path):
    sink, bridge = _bridge(tmp_path)
    events = []
    for stream, line in RUNNER_LIKE:
        events.extend(bridge.feed(line, stream=stream))
    sink.close()
    all_events = list(read_events(tmp_path / "events.jsonl"))
    assert _kinds(all_events) == [
        ("stage_started", "S02.resolve"),
        ("stage_finished", "S02.resolve"), ("stage_started", "S04.performance"),
        ("stage_finished", "S04.performance"), ("stage_started", "S05.contour"),
        ("stage_finished", "S05.contour"), ("stage_started", "S07.cooling"),
        ("stage_finished", "S07.cooling"), ("stage_started", "S07.structural"),
        ("stage_finished", "S07.structural"), ("stage_started", "S08.injector"),
        ("stage_finished", "S08.injector"), ("stage_started", "S14.summary"),
    ]
    assert [e.seq for e in all_events] == list(range(1, len(all_events) + 1))
    assert all_events[1:] == events  # feed returns what it emitted (the initial start is implicit)
    finished = [e for e in all_events if e.type == "stage_finished"]
    assert all(e.payload == {"status": "succeeded", "source": "legacy_split", "provisional": True}
               for e in finished)
    logs = [e for e in all_events if e.type == "log"]
    assert len(logs) == len(RUNNER_LIKE)
    assert logs[2].payload["line"] == "▸ Build plan  (13 kN)"  # ANSI stripped in events
    assert logs[3].stage == "S04.performance"  # a banner's own log line belongs to the new stage
    assert logs[6].payload["stream"] == "stderr" and logs[6].stage == "S05.contour"
    assert logs[10].stage == "S08.injector"  # the repeated cooling banner did not move back
    assert bridge.current_stage == "S14.summary"
    assert bridge.stages_seen == ("S02.resolve", "S04.performance", "S05.contour", "S07.cooling",
                                  "S07.structural", "S08.injector", "S14.summary")
    log_lines = (tmp_path / "log.txt").read_text(encoding="utf-8").split("\n")
    assert log_lines[2] == RUNNER_LIKE[2][1]  # raw (ANSI kept) in log.txt
    assert log_lines[1] == "" and len(log_lines) == len(RUNNER_LIKE) + 1


def test_write_handles_partial_lines_and_carriage_returns(tmp_path):
    sink, bridge = _bridge(tmp_path)
    for chunk in ("abc", "def\n", "crlf split\r", "\nnext", " line\r\n",
                  "progress 10%\rprogress 55%\rprogress 100%\n", "\r\n", "unterminated"):
        bridge.write(chunk)
    assert [line for _s, line in bridge.tail_lines] == [
        "abcdef", "crlf split", "next line", "progress 100%", ""]
    bridge.write(" then a redraw\rredrawn")  # a lone CR overwrites the partial line
    bridge.write(" and a trailing cr\r")  # undecided until flush
    bridge.flush_pending()
    assert [line for _s, line in bridge.tail_lines][-1] == "redrawn and a trailing cr"
    sink.close()
    log = (tmp_path / "log.txt").read_text(encoding="utf-8").split("\n")
    assert log[:-1] == ["abcdef", "crlf split", "next line", "progress 100%", "",
                        "redrawn and a trailing cr"]


def test_partial_lines_are_kept_per_stream_and_source(tmp_path):
    sink, bridge = _bridge(tmp_path)
    bridge.write("python half ", stream="stdout")
    bridge.write("native half ", stream="stdout", source="native")
    bridge.write("stderr half ", stream="stderr")
    bridge.write("done\n", stream="stdout")
    bridge.write("done\n", stream="stdout", source="native")
    bridge.write("done\n", stream="stderr")
    assert list(bridge.tail_lines) == [("stdout", "python half done"),
                                       ("stdout", "native half done"),
                                       ("stderr", "stderr half done")]
    sink.close()


def test_flush_pending_emits_unterminated_lines(tmp_path):
    sink, bridge = _bridge(tmp_path)
    bridge.write("first\nunterminated")
    bridge.write("trailing cr\r", stream="stderr")
    bridge.flush_pending()
    assert list(bridge.tail_lines) == [("stdout", "first"), ("stdout", "unterminated"),
                                       ("stderr", "trailing cr")]
    bridge.flush_pending()  # nothing left
    assert len(bridge.tail_lines) == 3
    sink.close()


def test_print_through_the_bridge_stream(tmp_path):
    sink, bridge = _bridge(tmp_path)
    out = bridge.stream("stdout")
    assert out.isatty() is False and out.fileno() == 1 and out.writable()
    print("\n" + "▸ Performance" + "  (LOX/RP-1)", file=out)  # the runner's banner idiom
    print("    Isp", 310, "s", file=out, flush=True)
    print("Traceback-ish line", file=bridge.stream("stderr"))
    assert bridge.current_stage == "S04.performance"
    assert list(bridge.tail_lines) == [("stdout", ""), ("stdout", "▸ Performance  (LOX/RP-1)"),
                                       ("stdout", "    Isp 310 s"), ("stderr", "Traceback-ish line")]
    sink.close()


def test_failure_hint_and_tail(tmp_path):
    sink, bridge = _bridge(tmp_path)
    bridge.feed("lrekit: error: nozzle expansion rejected: eps 4.524", stream="stderr")
    assert bridge.failure_hint == ("S03.thermo", "lrekit: error: nozzle expansion rejected: eps 4.524")
    bridge.feed("    injector gates FAILED — blocking chamber export; re-run with "
                "--allow-infeasible-injector to override.")
    assert bridge.failure_hint[0] == "S08.injector"  # the last hint wins, either stream
    for i in range(TAIL_LINES + 10):
        bridge.feed(f"line {i}", stream="stderr" if i % 2 else "stdout")
    tail = bridge.tail_lines
    assert len(tail) == TAIL_LINES and tail[-1] == ("stderr", f"line {TAIL_LINES + 9}")
    assert {stream for stream, _ in tail} == {"stdout", "stderr"}
    sink.close()


def test_long_lines_are_capped_in_events_not_in_the_log(tmp_path):
    sink, bridge = _bridge(tmp_path)
    long_line = "y" * (MAX_LOG_EVENT_CHARS + 500)
    bridge.feed(long_line)
    bridge.write("z" * (MAX_PARTIAL_LINE_CHARS + 1))  # no terminator, still emitted
    sink.close()
    logs = [e for e in read_events(tmp_path / "events.jsonl") if e.type == "log"]
    assert logs[0].payload["line"].startswith("y" * MAX_LOG_EVENT_CHARS)
    assert logs[0].payload["line"].endswith("[500 chars truncated]")
    assert len(logs) == 2
    assert (tmp_path / "log.txt").read_text(encoding="utf-8").split("\n")[0] == long_line


def test_unknown_initial_stage_or_bad_stream_is_refused(tmp_path):
    sink = EventSink(tmp_path / "events.jsonl", "r1")
    with pytest.raises(ValueError):
        BannerBridge(sink, tmp_path / "log.txt", initial_stage="contour")
    _sink, bridge = _bridge(tmp_path)
    with pytest.raises(ValueError):
        bridge.feed("x", stream="stdin")
    with pytest.raises(TypeError):
        bridge.write(b"bytes")


# --------------------------------------------------------------------------- #
# BannerBridge: cancel at a boundary                                            #
# --------------------------------------------------------------------------- #

def test_cancel_raises_at_the_next_banner(tmp_path):
    token = CancelToken(tmp_path)
    sink, bridge = _bridge(tmp_path, cancel=token)
    out = bridge.stream("stdout")
    print("▸ Performance  (LOX/RP-1)", file=out)
    print("    Isp 310 s", file=out)  # not a boundary: never checks
    token.request()
    print("    still in performance", file=out)
    with pytest.raises(CancelledError) as info:
        out.write("▸ Constructing contour  (rao-bvp)\n    after the banner, same write\n")
    assert (info.value.trigger, info.value.stage, info.value.reason) == (
        "cancel_file", "S05.contour", "user")
    sink.close()
    events = list(read_events(tmp_path / "events.jsonl"))
    assert _kinds(events)[-2:] == [("stage_finished", "S04.performance"),
                                   ("stage_started", "S05.contour")]
    # the whole write was logged before the raise
    assert events[-1].payload["line"] == "    after the banner, same write"
    assert bridge.current_stage == "S05.contour"


def test_time_from_cancel_file_to_raise_is_one_boundary(tmp_path):
    """A simulated runner prints banners with work between them; a thread cancels mid-stage.

    The raise must come at the first banner printed after ``CANCEL`` appeared,
    and within a few milliseconds of that banner: the check is one ``stat``.
    """

    token = CancelToken(tmp_path)
    sink, bridge = _bridge(tmp_path, cancel=token)
    out = bridge.stream("stdout")
    banners = ["▸ Performance", "▸ Constructing contour", "▸ MOC construction",
               "▸ Sizing wall + channels", "▸ Cooling analysis", "▸ Injector", "▸ Electric pump",
               "▸ Injector interface", "▸ Regen geometry", "▸ Done"]
    stage_gap_s = 0.04
    request_window: list[float] = []  # perf_counter before and after the file appeared

    def cancel_now() -> None:
        request_window.append(time.perf_counter())
        token.request()
        request_window.append(time.perf_counter())

    timer = threading.Timer(0.15, cancel_now)
    printed_at: list[float] = []
    timer.start()
    with pytest.raises(CancelledError) as info:
        for banner in banners:
            printed_at.append(time.perf_counter())
            print(banner, file=out)
            deadline = time.perf_counter() + stage_gap_s
            while time.perf_counter() < deadline:  # "work" inside the stage
                print("    working", file=out)
                time.sleep(0.005)
    raised_at = time.perf_counter()
    timer.join()
    sink.close()
    assert len(request_window) == 2, "the cancel timer never finished"
    requested, written = request_window
    # raised at the first banner after the file appeared: the banner before it
    # was checked while no file existed, the raising one after it began
    assert len(printed_at) >= 2 and printed_at[-2] < written and raised_at > requested
    assert raised_at - printed_at[-1] < 0.05  # the boundary check itself is cheap
    assert raised_at - requested < stage_gap_s + 0.5  # at most one stage of latency
    assert info.value.stage == bridge.current_stage
    assert bridge.current_stage in LEGACY_STAGE_ORDER


def test_no_cancel_raise_off_the_main_thread(tmp_path):
    token = CancelToken(tmp_path)
    token.request()
    sink, bridge = _bridge(tmp_path, cancel=token)
    errors: list[BaseException] = []

    def other() -> None:
        try:
            bridge.write("▸ Performance\n")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert errors == [] and bridge.current_stage == "S04.performance"
    with pytest.raises(CancelledError):
        bridge.write("▸ Constructing contour\n")  # the main thread does raise
    sink.close()


def test_armed_cancel_mid_stage_names_the_bridge_stage(tmp_path):
    """No banner for a while: the watcher interrupts the main thread instead."""

    token = CancelToken(tmp_path)
    sink, bridge = _bridge(tmp_path, cancel=token)
    out = bridge.stream("stdout")
    with pytest.raises(CancelledError) as info:
        with token.arm(current_stage=lambda: bridge.current_stage,
                       on_request=lambda request, trigger: sink.emit(
                           "cancel_requested", payload={"hard": request.hard, "trigger": trigger}),
                       poll_s=0.05):
            print("▸ Constructing contour", file=out)
            threading.Timer(0.1, token.request).start()
            started = time.monotonic()
            while time.monotonic() - started < 10.0:
                print("    contour iteration", file=out)  # bridge writes are critical sections
    sink.close()
    assert info.value.stage == "S05.contour" and info.value.trigger == "cancel_file"
    events = list(read_events(tmp_path / "events.jsonl"))
    assert [e.type for e in events].count("cancel_requested") == 1
    assert [e.seq for e in events] == list(range(1, len(events) + 1))  # nothing torn or reused
    logged = (tmp_path / "log.txt").read_text(encoding="utf-8").count("contour iteration")
    assert logged == len([e for e in events if e.payload.get("line") == "    contour iteration"])


# --------------------------------------------------------------------------- #
# BannerBridge: attach / detach                                                 #
# --------------------------------------------------------------------------- #

def test_attach_replaces_python_streams_and_restores_them_on_error(tmp_path):
    sink, bridge = _bridge(tmp_path, heartbeat_s=0.03)
    before = (sys.stdout, sys.stderr)
    with pytest.raises(RuntimeError, match="runner blew up"):
        with bridge:
            assert sys.stdout is bridge.stream("stdout") and sys.stdout.isatty() is False
            print("▸ Performance")
            print("to stderr", file=sys.stderr)
            sys.stdout.write("no newline at the end")
            time.sleep(0.15)
            raise RuntimeError("runner blew up")
    assert (sys.stdout, sys.stderr) == before
    with pytest.raises(RuntimeError):
        bridge.attach()  # attaches once
    events = list(read_events(tmp_path / "events.jsonl"))
    sink.close()
    assert ("stage_started", "S04.performance") in _kinds(events)
    assert [e.type for e in events].count("heartbeat") >= 2
    assert ("stdout", "no newline at the end") in bridge.tail_lines  # flushed at detach
    assert ("stderr", "to stderr") in bridge.tail_lines


_ATTACH_CHILD = textwrap.dedent(r"""
    import os, subprocess, sys, time
    from pathlib import Path
    from lrekit.service.events import BannerBridge, EventSink

    run = Path(sys.argv[1])
    sink = EventSink(run / "events.jsonl", "r1")
    bridge = BannerBridge(sink, run / "log.txt", heartbeat_s=0.05, native_poll_s=0.02)
    with bridge:
        print("▸ Performance  (LOX/RP-1)")
        print("isatty", sys.stdout.isatty())
        os.write(1, b"native stdout line\n")
        os.write(2, "native stderr line ω\n".encode())
        print("python stderr line", file=sys.stderr)
        subprocess.run(["/bin/echo", "child process line"], check=True)
        os.write(1, b"native partial")
        sys.stdout.write("python partial")
        time.sleep(0.2)
    sink.close()
    print("after detach", flush=True)
    os.write(1, b"native after detach\n")
""")


def test_attach_captures_native_output_in_a_child_process(tmp_path):
    result = subprocess.run(
        [sys.executable, "-s", "-c", _ATTACH_CHILD, str(tmp_path)], capture_output=True,
        text=True, timeout=60, cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(SRC), "NO_COLOR": "1"})
    assert result.returncode == 0, result.stderr[-2000:]
    # fds and streams were restored: only post-detach output reached the real stdout
    assert result.stdout.splitlines() == ["after detach", "native after detach"]
    assert result.stderr == ""
    log = (tmp_path / "log.txt").read_text(encoding="utf-8").splitlines()
    for line in ("▸ Performance  (LOX/RP-1)", "isatty False", "native stdout line",
                 "native stderr line ω", "python stderr line", "child process line",
                 "native partial", "python partial"):
        assert line in log, (line, log)
    events = list(read_events(tmp_path / "events.jsonl"))
    assert _kinds(events)[:3] == [("stage_started", "S02.resolve"),
                                  ("stage_finished", "S02.resolve"),
                                  ("stage_started", "S04.performance")]
    streams = {e.payload["line"]: e.payload["stream"] for e in events if e.type == "log"}
    assert streams["native stderr line ω"] == "stderr"
    assert streams["native stdout line"] == "stdout"
    assert streams["child process line"] == "stdout"
    assert [e.type for e in events].count("heartbeat") >= 1
    assert "native stdout line" in (tmp_path / NATIVE_STDOUT_FILENAME).read_text(encoding="utf-8")
