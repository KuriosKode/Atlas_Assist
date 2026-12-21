"""Week 3 deterministic unit, thread-safety, and benchmark tests for `ThreadedCamera`.

Maps to TEST_PLAN.md & ACCEPTANCE_TESTS.md:
- AC01    : Bounded latest-frame mailbox, no duplicates, measured retrieval & dropped count
- SEN-T04 : Strictly monotonic unique `frame_id`s and `last_seen_id` deduplication
- SEN-T05 : `read_latest()` retrieval latency < 0.200 ms under concurrent producer load
- SEN-T06 : Mid-stream disconnect bounded retry, fail-closed `CAMERA_LOST`, no busy-wait
- SEN-T07 : `stop()` and context manager close capture handle exclusively
- SEN-T08 : Zero dangling worker threads after `stop()` / `__exit__`
- SEN-T09 : Immutable buffer ownership (`writeable=False`, immune to driver buffer reuse)
- SEN-T10 : Invalid driver frames blocked without corrupting mailbox
- PERF-T03: Sub-0.2 ms retrieval mean and p95
- RES-T09 : Clean shutdown under concurrent consumer/producer load
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
import pytest

from atlas_assist.sensing.threaded_camera import (
    ThreadedCamera,
    configure_and_open_capture,
)
from benchmarks.bench_week3_threading import (
    format_week3_comparison_report,
    run_single_threaded_benchmark,
    run_threaded_camera_benchmark,
)


def _wait_until(
    predicate: Any,
    timeout_s: float = 2.0,
    poll_s: float = 0.002,
) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return bool(predicate())


class _SteppedFakeCapture:
    """Thread-safe fake VideoCapture allowing deterministic frame release in tests."""

    def __init__(
        self,
        frames: list[tuple[bool, Any]],
        *,
        opened: bool = True,
        pace_s: float = 0.0,
        eof_pace_s: float = 0.01,
        gate: Optional[threading.Semaphore] = None,
    ) -> None:
        self._frames = list(frames)
        self._opened = opened
        self._pace_s = pace_s
        self._eof_pace_s = eof_pace_s
        self._gate = gate
        self._unblocked = False
        self._lock = threading.Lock()
        self.props: dict[int, float] = {}
        self.released: bool = False
        self.read_calls: int = 0

    def unblock(self) -> None:
        with self._lock:
            self._unblocked = True
        if self._gate is not None:
            for _ in range(16):
                self._gate.release()

    def isOpened(self) -> bool:
        with self._lock:
            return self._opened and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        with self._lock:
            self.props[prop_id] = value
            return True

    def get(self, prop_id: int) -> float:
        with self._lock:
            return self.props.get(prop_id, 0.0)

    def read(self) -> tuple[bool, Any]:
        if self._gate is not None:
            while True:
                with self._lock:
                    if self._unblocked:
                        break
                if self._gate.acquire(timeout=0.01):
                    break
        if self._pace_s > 0.0:
            time.sleep(self._pace_s)
        with self._lock:
            self.read_calls += 1
            if self._frames:
                return self._frames.pop(0)
        if self._eof_pace_s > 0.0:
            time.sleep(self._eof_pace_s)
        return False, None

    def release(self) -> None:
        with self._lock:
            self.released = True


class _ContinuousRingBufferCapture:
    """Simulates a hardware driver overwriting a single shared C++ ring buffer at high FPS."""

    def __init__(
        self,
        height: int = 480,
        width: int = 640,
        interval_s: float = 0.002,
    ) -> None:
        self._shared_driver_buf = np.zeros((height, width, 3), dtype=np.uint8)
        self._interval_s = interval_s
        self._counter = 0
        self.released = False
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: float(width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(height),
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_BUFFERSIZE: 1.0,
        }

    def isOpened(self) -> bool:
        return not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        return self.props.get(prop_id, 0.0)

    def read(self) -> tuple[bool, np.ndarray]:
        if self._interval_s > 0.0:
            time.sleep(self._interval_s)
        self._counter = (self._counter + 1) % 251
        # Mutate the SAME driver ndarray in-place on every read to test SEN-T09!
        self._shared_driver_buf[:, :, 0] = np.uint8(self._counter)
        self._shared_driver_buf[:, :, 1] = np.uint8((self._counter * 3) % 256)
        self._shared_driver_buf[:, :, 2] = np.uint8((self._counter * 7) % 256)
        return True, self._shared_driver_buf

    def release(self) -> None:
        self.released = True


def _make_distinct_frame(
    val_b: int, val_g: int, val_r: int, height: int = 48, width: int = 64
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = np.uint8(val_b)
    frame[:, :, 1] = np.uint8(val_g)
    frame[:, :, 2] = np.uint8(val_r)
    # Asymmetric top-left sentinel pixel to verify horizontal flip orientation.
    frame[0, 0] = np.array([11, 22, 33], dtype=np.uint8)
    frame[0, -1] = np.array([99, 88, 77], dtype=np.uint8)
    return frame


# ---------------------------------------------------------------------------
# SEN-T04 & R06: Monotonic frame_id, deduplication, and dropped-frame counting
# ---------------------------------------------------------------------------


def test_sen_t04_unique_frame_ids_deduplication_and_dropped_frame_count() -> None:
    gate = threading.Semaphore(0)
    frames = [
        (True, _make_distinct_frame(10, 20, 30)),
        (True, _make_distinct_frame(40, 50, 60)),
        (True, _make_distinct_frame(70, 80, 90)),
        (True, _make_distinct_frame(100, 110, 120)),
    ]
    fake_cap = _SteppedFakeCapture(frames, gate=gate)
    mono_times = iter([10.0, 10.033, 10.066, 10.100, 10.133, 10.166])

    with ThreadedCamera(
        width=64,
        height=48,
        max_consecutive_failures=100,
        retry_delay_s=0.02,
        capture_factory=lambda *_a: fake_cap,
        monotonic_fn=lambda: next(mono_times, 10.200),
        platform="win32",
    ) as cam:
        try:
            # Before first frame completes: read_latest returns None.
            assert cam.read_latest() is None

            # Release frame 1.
            gate.release()
            assert _wait_until(lambda: cam.frames_captured == 1)

            f1 = cam.read_latest(last_seen_id=-1)
            assert f1 is not None
            assert f1.frame_id == 1
            assert f1.timestamp == pytest.approx(10.0)
            assert cam.dropped_frames == 0

            # Immediate re-read with last_seen_id=1 must return None (no duplicate processing).
            assert cam.read_latest(last_seen_id=f1.frame_id) is None

            # Producer captures frame 2 AND frame 3 before consumer polls -> frame 2 is overwritten!
            gate.release()
            assert _wait_until(lambda: cam.frames_captured == 2)
            gate.release()
            assert _wait_until(lambda: cam.frames_captured == 3)

            f3 = cam.read_latest(last_seen_id=f1.frame_id)
            assert f3 is not None
            assert f3.frame_id == 3
            assert cam.dropped_frames == 1

            # Release frame 4 and verify capture progression.
            gate.release()
            assert _wait_until(lambda: cam.frames_captured == 4)
        finally:
            fake_cap.unblock()

    assert fake_cap.released is True


# ---------------------------------------------------------------------------
# SEN-T09 & R05: Read-only snapshots, zero driver buffer aliasing, flip & RGB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flip_horizontal", [True, False])
def test_sen_t09_flip_horizontal_and_rgb_conversion_accuracy(
    flip_horizontal: bool,
) -> None:
    raw = _make_distinct_frame(15, 125, 235, height=48, width=64)
    fake_cap = _SteppedFakeCapture([(True, raw.copy())], eof_pace_s=0.02)

    with ThreadedCamera(
        width=64,
        height=48,
        flip_horizontal=flip_horizontal,
        max_consecutive_failures=100,
        retry_delay_s=0.02,
        capture_factory=lambda *_a: fake_cap,
        platform="win32",
    ) as cam:
        assert _wait_until(lambda: cam.frames_captured >= 1)
        frame = cam.read_latest()
        assert frame is not None

        expected_bgr = raw[:, ::-1, :] if flip_horizontal else raw
        assert np.array_equal(frame.bgr, expected_bgr)
        assert np.array_equal(frame.rgb[:, :, 0], frame.bgr[:, :, 2])
        assert np.array_equal(frame.rgb[:, :, 1], frame.bgr[:, :, 1])
        assert np.array_equal(frame.rgb[:, :, 2], frame.bgr[:, :, 0])

        # Enforce read-only ndarray contract (R05, SEN-T09).
        assert frame.bgr.flags.writeable is False
        assert frame.rgb.flags.writeable is False
        with pytest.raises(ValueError):
            frame.bgr[0, 0, 0] = 0
        with pytest.raises(ValueError):
            frame.rgb[0, 0, 0] = 0


def test_sen_t09_driver_in_place_ring_buffer_overwrite_never_mutates_consumer_frame() -> None:
    ring_cap = _ContinuousRingBufferCapture(height=120, width=160, interval_s=0.001)

    with ThreadedCamera(
        width=160,
        height=120,
        capture_factory=lambda *_a: ring_cap,
        platform="win32",
    ) as cam:
        assert _wait_until(lambda: cam.frames_captured >= 2)
        first = cam.read_latest()
        assert first is not None
        bgr_snapshot = first.bgr.copy()
        rgb_snapshot = first.rgb.copy()

        # Let producer overwrite the shared driver buffer at least 15 more times.
        target_count = cam.frames_captured + 15
        assert _wait_until(lambda: cam.frames_captured >= target_count)

        # Consumer's held CameraFrame must remain 100% unmutated!
        assert np.array_equal(first.bgr, bgr_snapshot)
        assert np.array_equal(first.rgb, rgb_snapshot)


# ---------------------------------------------------------------------------
# SEN-T05 & PERF-T03: read_latest() < 0.200 ms under concurrent producer load
# ---------------------------------------------------------------------------


def test_sen_t05_and_perf_t03_read_latest_under_0_2_ms_under_load() -> None:
    ring_cap = _ContinuousRingBufferCapture(height=480, width=640, interval_s=0.004)
    latencies_ms: list[float] = []

    with ThreadedCamera(
        width=640,
        height=480,
        capture_factory=lambda *_a: ring_cap,
        platform="win32",
    ) as cam:
        assert _wait_until(lambda: cam.frames_captured >= 3)
        last_id = -1

        for _ in range(250):
            t0 = time.perf_counter_ns()
            frame = cam.read_latest(last_seen_id=last_id)
            t1 = time.perf_counter_ns()
            latencies_ms.append((t1 - t0) * 1e-6)
            if frame is not None:
                last_id = frame.frame_id
            time.sleep(0.001)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95.0))
    assert mean_ms < 0.200, f"read_latest() mean={mean_ms:.4f} ms exceeded 0.200 ms"
    assert p95_ms < 0.200, f"read_latest() p95={p95_ms:.4f} ms exceeded 0.200 ms"


# ---------------------------------------------------------------------------
# SEN-T06, SEN-T07, SEN-T08, SEN-T10, RES-T09: Disconnect, invalid frames, stop
# ---------------------------------------------------------------------------


def test_sen_t06_disconnect_bounded_retry_fails_closed_and_clears_stale_frame() -> None:
    good = _make_distinct_frame(50, 60, 70)
    # Deliver 2 valid frames, then permanently fail (simulating unplugged USB webcam).
    created_caps: list[_SteppedFakeCapture] = []

    def factory(*_args: Any) -> _SteppedFakeCapture:
        if not created_caps:
            cap = _SteppedFakeCapture([(True, good), (True, good)], opened=True)
        else:
            # Reopen attempts after unplug fail to open.
            cap = _SteppedFakeCapture([], opened=False)
        created_caps.append(cap)
        return cap

    threads_before = threading.active_count()
    cam = ThreadedCamera(
        width=64,
        height=48,
        max_consecutive_failures=5,
        retry_delay_s=0.005,
        capture_factory=factory,
        platform="win32",
    ).start()

    try:
        assert _wait_until(lambda: cam.camera_lost, timeout_s=2.0)
        assert cam.fault_reason == "CAMERA_LOST"
        # Stale frame must NOT remain readable once camera_lost latches (R08, R12).
        assert cam.read_latest(last_seen_id=-1) is None
        # Worker thread must terminate on its own (no infinite busy-wait loop).
        assert _wait_until(lambda: not cam.is_running, timeout_s=1.0)
    finally:
        cam.stop()

    assert all(c.released for c in created_caps)
    assert threading.active_count() == threads_before


def test_sen_t10_invalid_driver_frames_blocked_without_corrupting_valid_stream() -> None:
    good1 = _make_distinct_frame(10, 20, 30)
    bad_float = np.zeros((48, 64, 3), dtype=np.float64)
    bad_gray = np.zeros((48, 64), dtype=np.uint8)
    good2 = _make_distinct_frame(90, 100, 110)

    fake_cap = _SteppedFakeCapture(
        [(True, good1), (True, bad_float), (True, bad_gray), (True, good2)],
        eof_pace_s=0.02,
    )

    with ThreadedCamera(
        width=64,
        height=48,
        max_consecutive_failures=100,
        retry_delay_s=0.02,
        capture_factory=lambda *_a: fake_cap,
        platform="win32",
    ) as cam:
        assert _wait_until(lambda: cam.frames_captured == 2)
        assert cam.invalid_frames == 2
        latest = cam.read_latest()
        assert latest is not None
        assert latest.frame_id == 2
        assert latest.bgr.dtype == np.uint8


def test_sen_t07_and_sen_t08_startup_failure_spawns_no_threads_and_releases_handles() -> None:
    threads_before = threading.active_count()
    handles: list[_SteppedFakeCapture] = []

    def failing_factory(*_args: Any) -> _SteppedFakeCapture:
        cap = _SteppedFakeCapture([], opened=False)
        handles.append(cap)
        return cap

    cam = ThreadedCamera(capture_factory=failing_factory, platform="win32")
    with pytest.raises(RuntimeError, match="CAMERA_LOST"):
        cam.start()

    assert len(handles) == 2
    assert all(h.released for h in handles)
    assert threading.active_count() == threads_before


def test_od12_stop_timeout_raises_explicit_fault_when_native_driver_blocks() -> None:
    unblock_driver = threading.Event()

    class _HungCapture:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def get(self, _prop: int) -> float:
            return 0.0

        def read(self) -> tuple[bool, Any]:
            unblock_driver.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            self.released = True

    hung_cap = _HungCapture()
    cam = ThreadedCamera(
        capture_factory=lambda *_a: hung_cap,
        stop_timeout_s=0.05,
        platform="win32",
    ).start()

    try:
        with pytest.raises(TimeoutError, match="STOPPED"):
            cam.stop(timeout_s=0.04)
        assert cam.fault_reason == "STOP_TIMEOUT"
        assert cam.read_latest() is None
    finally:
        # Release the simulated hang so the test leaves zero background threads behind.
        unblock_driver.set()
        assert _wait_until(lambda: not cam.is_running, timeout_s=1.0)
        cam.stop(timeout_s=0.5)


def test_configure_and_open_capture_diagnostics_and_mjpg_negotiation() -> None:
    fake_cap = _SteppedFakeCapture([], opened=True)
    cap, diag = configure_and_open_capture(
        camera_index=0,
        width=640,
        height=480,
        target_fps=30.0,
        buffer_size=1,
        prefer_mjpg=True,
        backend_preference="dshow",
        capture_factory=lambda *_a: fake_cap,
        platform="win32",
    )
    try:
        assert diag.backend_name == "CAP_DSHOW"
        assert diag.reported_fourcc == "MJPG"
        assert diag.reported_fps == 30.0
        assert diag.buffer_size_set_accepted is True
        assert diag.reported_buffer_size == 1.0
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Week 3 Benchmark Harness & CLI Verification
# ---------------------------------------------------------------------------


def test_week3_benchmark_harness_compares_single_and_threaded_cleanly() -> None:
    single = run_single_threaded_benchmark(
        width=160,
        height=120,
        simulated_load_ms=2.0,
        duration_s=0.05,
        warmup_frames=2,
        capture_factory=lambda *_a: _ContinuousRingBufferCapture(
            height=120, width=160, interval_s=0.002
        ),
        load_fn=lambda ms: ms,
        target_platform="win32",
    )
    threaded = run_threaded_camera_benchmark(
        width=160,
        height=120,
        simulated_load_ms=2.0,
        duration_s=0.05,
        warmup_frames=2,
        poll_sleep_s=0.0005,
        capture_factory=lambda *_a: _ContinuousRingBufferCapture(
            height=120, width=160, interval_s=0.002
        ),
        load_fn=lambda ms: (time.sleep(0.003) or ms),
        target_platform="win32",
    )

    assert single.unique_frames >= 1
    assert threaded.unique_frames >= 1
    assert threaded.dangling_threads == 0
    assert threaded.read_latest_call_stats_ms.mean_ms < 0.2

    report = format_week3_comparison_report(single, threaded, simulated_load_ms=22.0)
    assert "Single-Threaded Synchronous VideoCapture" in report
    assert "Decoupled Multithreaded ThreadedCamera" in report
    assert "Clean shutdown (0 leaked)   : PASS" in report


def test_bench_week3_cli_help_runs_cleanly_without_warnings() -> None:
    script_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "bench_week3_threading.py"
    )
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", str(script_path), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr


def test_def003_wait_for_next_frame_wakes_immediately_without_timer_tick_quantization() -> None:
    gate = threading.Semaphore(0)
    f1 = _make_distinct_frame(10, 20, 30)
    f2 = _make_distinct_frame(40, 50, 60)
    fake_cap = _SteppedFakeCapture([(True, f1), (True, f2)], gate=gate)

    with ThreadedCamera(
        width=64,
        height=48,
        max_consecutive_failures=100,
        retry_delay_s=0.02,
        capture_factory=lambda *_a: fake_cap,
        platform="win32",
    ) as cam:
        try:
            gate.release()
            assert _wait_until(lambda: cam.frames_captured == 1)
            first = cam.read_latest()
            assert first is not None

            # Measure pure kernel condition-variable wakeup latency from gate.release()
            # without mixing Windows' 15.6 ms time.sleep tick into the timed interval.
            t_release_ns = [0]

            def delayed_publish() -> None:
                time.sleep(0.005)
                t_release_ns[0] = time.perf_counter_ns()
                gate.release()

            helper = threading.Thread(target=delayed_publish, daemon=True)
            helper.start()
            ready = cam.wait_for_next_frame(last_seen_id=first.frame_id, timeout_s=1.0)
            t_woke_ns = time.perf_counter_ns()
            helper.join(timeout=1.0)

            assert ready is True
            assert t_release_ns[0] > 0
            wakeup_ms = (t_woke_ns - t_release_ns[0]) * 1e-6
            assert wakeup_ms < 15.0
            second = cam.read_latest(last_seen_id=first.frame_id)
            assert second is not None
            assert second.frame_id == 2
        finally:
            fake_cap.unblock()

