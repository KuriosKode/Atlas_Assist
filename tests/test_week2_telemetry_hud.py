"""Week 2 deterministic unit and micro-benchmark tests for `TelemetryHUD`.

Maps to TEST_PLAN.md & UI_UX_SPECIFICATION.md:
- UI03     : Actual FPS, frame latency, resolution, and simulated delay; no fake FPS on frame 1
- PERF-T02 : Deterministic stage/loop mean, p95, p99 latency statistics
- PERF-T04 : TelemetryHUD.draw() CPU overhead < 0.5 ms per 640x480 uint8 frame
- SEN-T07  : Unconditional camera/window cleanup on exit or mid-stream camera loss
- SEN-T10  : Invalid frame dtypes/shapes and non-finite/negative timing inputs blocked (R08)
- UI-T02   : Clean keyboard exit on 'q' and ESC (27)
"""

from __future__ import annotations

import gc
import subprocess
import sys
import tracemalloc
from typing import Any, Optional

import numpy as np
import pytest

from atlas_assist.ui.telemetry_hud import (
    TelemetryHUD,
    compute_latency_stats,
    run_telemetry_demo,
)


class _FakeClockNs:
    """Deterministic monotonic nanosecond clock for zero-sleep timing tests."""

    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now_ns: int = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, delta_ms: float) -> None:
        self.now_ns += int(round(delta_ms * 1_000_000.0))

    def advance_ns(self, delta_ns: int) -> None:
        self.now_ns += delta_ns


class _FakeCapture:
    """Deterministic fake cv2.VideoCapture adapter for demo lifecycle tests."""

    def __init__(
        self,
        frame: np.ndarray,
        max_reads: Optional[int] = None,
        read_cost_ms: float = 0.0,
        clock: Optional[_FakeClockNs] = None,
    ) -> None:
        self._frame = frame
        self._max_reads = max_reads
        self._read_cost_ms = read_cost_ms
        self._clock = clock
        self.reads: int = 0
        self.released: bool = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._clock is not None and self._read_cost_ms > 0.0:
            self._clock.advance_ms(self._read_cost_ms)
        self.reads += 1
        if self._max_reads is not None and self.reads > self._max_reads:
            return False, None
        return True, self._frame

    def release(self) -> None:
        self.released = True


def _make_bgr_frame(
    height: int = 480, width: int = 640, seed: int = 202602
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# UI03 & W02 Exit Criteria: Zero first dt handling and rolling EMA FPS math
# ---------------------------------------------------------------------------


def test_ui03_first_frame_and_zero_dt_do_not_divide_by_zero_or_fake_fps() -> None:
    clock = _FakeClockNs()
    hud = TelemetryHUD(alpha=0.1, clock_ns=clock)
    frame = _make_bgr_frame(480, 640)

    # Frame 1: no prior timestamp -> dt_ms == 0.0, rolling_fps == 0.0 (no fake FPS).
    out1 = hud.draw(frame)
    assert out1.shape == (480, 640, 3)
    assert out1.dtype == np.uint8
    assert hud.last_dt_ms == 0.0
    assert hud.rolling_fps == 0.0
    assert hud.sample_count == 0
    assert hud.get_frame_dt_stats() is None

    # Frame 2 with zero elapsed nanoseconds -> still no ZeroDivisionError or NaN/Inf.
    out2 = hud.draw(frame)
    assert out2.dtype == np.uint8
    assert hud.last_dt_ms == 0.0
    assert hud.rolling_fps == 0.0
    assert hud.sample_count == 0

    # Explicit dt_ms=0.0 must also succeed cleanly.
    out3 = hud.draw(frame, dt_ms=0.0)
    assert out3.dtype == np.uint8
    assert hud.rolling_fps == 0.0


def test_ui03_exponential_rolling_fps_smoothing_alpha_0_1() -> None:
    clock = _FakeClockNs()
    hud = TelemetryHUD(alpha=0.1, clock_ns=clock)

    # Tick 1 (initial anchor)
    m0 = hud.tick()
    assert m0.dt_ms == 0.0
    assert m0.rolling_fps == 0.0

    # Tick 2: 25.0 ms -> instantaneous 40.0 FPS seeds rolling FPS to 40.0
    clock.advance_ms(25.0)
    m1 = hud.tick()
    assert m1.dt_ms == pytest.approx(25.0, rel=1e-6)
    assert m1.rolling_fps == pytest.approx(40.0, rel=1e-6)

    # Tick 3: 50.0 ms -> instantaneous 20.0 FPS -> 0.1 * 20 + 0.9 * 40 = 38.0 FPS
    clock.advance_ms(50.0)
    m2 = hud.tick()
    assert m2.dt_ms == pytest.approx(50.0, rel=1e-6)
    assert m2.rolling_fps == pytest.approx(38.0, rel=1e-6)

    # Tick 4: 50.0 ms -> instantaneous 20.0 FPS -> 0.1 * 20 + 0.9 * 38 = 36.2 FPS
    clock.advance_ms(50.0)
    m3 = hud.tick()
    assert m3.rolling_fps == pytest.approx(36.2, rel=1e-6)
    assert m3.sample_count == 3


# ---------------------------------------------------------------------------
# PERF-T02 & R06/R15: 300-frame latency percentiles and bounded history
# ---------------------------------------------------------------------------


def test_perf_t02_300_frame_latency_percentiles_and_bounded_window() -> None:
    clock = _FakeClockNs()
    hud = TelemetryHUD(alpha=0.1, history_size=300, clock_ns=clock)
    hud.tick()  # Anchor frame

    expected_window: list[float] = []
    # Push 450 intervals to verify bounded 300-sample retention (no unbounded growth).
    for idx in range(450):
        if idx < 150:
            dt = 10.0  # Older samples that must roll out of the 300-frame window
        elif idx < 420:
            dt = 33.0  # 270 samples at 33.0 ms (90% of final 300 window)
        elif idx < 445:
            dt = 42.0  # 25 samples at 42.0 ms
        else:
            dt = 60.0  # 5 samples at 60.0 ms (top ~1.67%)
        clock.advance_ms(dt)
        hud.tick()
        if idx >= 150:
            expected_window.append(dt)

    assert hud.sample_count == 300
    stats = hud.get_frame_dt_stats()
    assert stats is not None
    assert stats.count == 300
    assert stats.min_ms == pytest.approx(33.0, rel=1e-6)
    assert stats.max_ms == pytest.approx(60.0, rel=1e-6)
    assert stats.mean_ms == pytest.approx(float(np.mean(expected_window)), rel=1e-6)
    assert stats.p95_ms == pytest.approx(
        float(np.percentile(expected_window, 95.0)), rel=1e-6
    )
    assert stats.p99_ms == pytest.approx(
        float(np.percentile(expected_window, 99.0)), rel=1e-6
    )


# ---------------------------------------------------------------------------
# R05 & Boundary Geometry: Non-mutating draw(), uint8 preservation, small frames
# ---------------------------------------------------------------------------


def test_r05_draw_does_not_mutate_input_and_renders_visible_hud_bar() -> None:
    clock = _FakeClockNs()
    hud = TelemetryHUD(clock_ns=clock)
    frame_bgr = _make_bgr_frame(480, 640)
    snapshot = frame_bgr.copy()

    clock.advance_ms(33.3)
    hud.tick()
    clock.advance_ms(33.3)
    out = hud.draw(frame_bgr, extra_status="DRY-RUN | delay=0ms")

    assert out.shape == (480, 640, 3)
    assert out.dtype == np.uint8
    assert np.shares_memory(frame_bgr, out) is False
    assert np.array_equal(frame_bgr, snapshot)
    # Top-left HUD bar region must differ from source image pixels.
    assert not np.array_equal(out[8:60, 8:360], frame_bgr[8:60, 8:360])


@pytest.mark.parametrize("shape", [(16, 32, 3), (40, 90, 3), (720, 1280, 3)])
def test_draw_handles_boundary_resolutions_and_long_status_safely(
    shape: tuple[int, int, int],
) -> None:
    hud = TelemetryHUD()
    frame = np.zeros(shape, dtype=np.uint8)
    out = hud.draw(frame, extra_status="X" * 200, dt_ms=33.3)
    assert out.shape == shape
    assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# PERF-T04: Sub-0.5 ms HUD draw() budget & steady-state memory retention
# ---------------------------------------------------------------------------


def test_draw_reuses_internal_canvas_and_supports_copy_output() -> None:
    hud = TelemetryHUD()
    frame_bgr = _make_bgr_frame(480, 640)

    out1 = hud.draw(frame_bgr, dt_ms=33.3)
    out2 = hud.draw(frame_bgr, dt_ms=33.3)
    assert out1 is out2
    assert np.shares_memory(frame_bgr, out1) is False

    out_independent = hud.draw(frame_bgr, dt_ms=33.3, copy_output=True)
    assert out_independent is not out2
    assert np.shares_memory(out_independent, out2) is False


def test_perf_t04_draw_executes_under_0_5_ms_with_no_memory_leak() -> None:
    frame_bgr = _make_bgr_frame(480, 640)
    hud = TelemetryHUD(history_size=300)

    # Warm up OpenCV glyph rasterizer and preallocated internal render canvas.
    for _ in range(25):
        _ = hud.draw(frame_bgr, extra_status="DRY-RUN | delay=0ms")
    hud.reset()

    # 1. Measure pure wall-clock draw() overhead without tracemalloc profiler hooks.
    for _ in range(300):
        out = hud.draw(frame_bgr, extra_status="DRY-RUN | delay=0ms")
        assert out.dtype == np.uint8

    draw_stats = hud.get_draw_overhead_stats()
    assert draw_stats is not None
    assert draw_stats.count == 300
    assert draw_stats.mean_ms < 0.5, (
        f"PERF-T04 violated: TelemetryHUD.draw() mean={draw_stats.mean_ms:.3f} ms "
        f"(p95={draw_stats.p95_ms:.3f} ms) exceeded 0.500 ms budget."
    )

    # 2. Verify bounded steady-state Python memory retention separately under tracemalloc.
    gc.collect()
    tracemalloc.start()
    try:
        snap_before = tracemalloc.take_snapshot()
        for _ in range(120):
            _ = hud.draw(frame_bgr, extra_status="DRY-RUN | delay=0ms")
        gc.collect()
        snap_after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    retained_bytes = sum(
        stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno")
    )
    assert retained_bytes < 16_384


# ---------------------------------------------------------------------------
# R08 & SEN-T10: Invalid parameters, non-monotonic clocks, and invalid frames
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_alpha", [0.0, -0.1, 1.01, float("nan"), float("inf")])
def test_r08_invalid_alpha_rejected(bad_alpha: float) -> None:
    with pytest.raises(ValueError, match="INVALID_ALPHA"):
        TelemetryHUD(alpha=bad_alpha)


def test_r08_invalid_history_size_rejected() -> None:
    with pytest.raises(ValueError, match="INVALID_HISTORY"):
        TelemetryHUD(history_size=0)


@pytest.mark.parametrize("bad_dt", [-0.01, -10.0, float("nan"), float("inf")])
def test_r08_invalid_dt_ms_rejected(bad_dt: float) -> None:
    hud = TelemetryHUD()
    with pytest.raises(ValueError, match="INVALID_DT"):
        hud.record_dt_ms(bad_dt)


def test_r08_non_monotonic_backwards_clock_rejected() -> None:
    clock = _FakeClockNs(start_ns=5_000_000_000)
    hud = TelemetryHUD(clock_ns=clock)
    hud.tick()
    clock.advance_ns(-1_000)
    with pytest.raises(ValueError, match="NON_MONOTONIC_CLOCK"):
        hud.tick()


@pytest.mark.parametrize(
    "bad_frame",
    [
        None,
        [[0, 0, 0]],
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 4), dtype=np.uint8),
        np.zeros((480, 640, 3), dtype=np.float64),
        np.zeros((0, 640, 3), dtype=np.uint8),
    ],
)
def test_sen_t10_invalid_frames_rejected_by_draw(bad_frame: Any) -> None:
    hud = TelemetryHUD()
    with pytest.raises(ValueError, match="INVALID_FRAME"):
        hud.draw(bad_frame)  # type: ignore[arg-type]


def test_compute_latency_stats_rejects_empty_or_invalid_samples() -> None:
    with pytest.raises(ValueError, match="EMPTY_SAMPLES"):
        compute_latency_stats([])
    with pytest.raises(ValueError, match="INVALID_SAMPLES"):
        compute_latency_stats([10.0, -1.0])
    with pytest.raises(ValueError, match="INVALID_SAMPLES"):
        compute_latency_stats([10.0, float("nan")])


# ---------------------------------------------------------------------------
# CLI Demo Lifecycle: 300-frame simulated 35 ms delay, q/ESC exit, fault cleanup
# ---------------------------------------------------------------------------


def test_demo_simulated_35ms_delay_logs_300_frame_stats_and_cleans_up() -> None:
    clock = _FakeClockNs()
    frame = _make_bgr_frame(480, 640)
    fake_cap = _FakeCapture(frame=frame, read_cost_ms=2.0, clock=clock)
    sleep_calls: list[float] = []
    logs: list[str] = []
    destroyed = {"count": 0}

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        clock.advance_ms(seconds * 1000.0)

    # 301 frames produce exactly 300 inter-frame dt intervals.
    rc = run_telemetry_demo(
        simulate_delay_ms=35.0,
        stats_window=300,
        max_frames=301,
        capture_factory=lambda *_a: fake_cap,
        imshow_fn=lambda _name, _img: None,
        wait_key_fn=lambda _delay: -1,
        destroy_windows_fn=lambda: destroyed.__setitem__("count", destroyed["count"] + 1),
        clock_ns=clock,
        sleep_fn=fake_sleep,
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 0
    assert len(sleep_calls) == 301
    assert all(s == pytest.approx(0.035) for s in sleep_calls)
    assert fake_cap.released is True
    assert destroyed["count"] == 1
    assert len(logs) == 1
    report = logs[0]
    assert "simulate_delay_ms  : 35.0" in report
    assert "unique_frames_read : 301" in report
    assert "frame_loop_dt_ms   : n=300, mean=37.000, p95=37.000, p99=37.000" in report
    assert "hud_draw_ms        : n=300" in report


@pytest.mark.parametrize("exit_key", [ord("q"), 27])
def test_ui_t02_demo_exits_cleanly_on_q_or_esc(exit_key: int) -> None:
    clock = _FakeClockNs()
    frame = _make_bgr_frame(480, 640)
    fake_cap = _FakeCapture(frame=frame, read_cost_ms=33.3, clock=clock)
    keys = [-1, -1, exit_key]
    destroyed = {"count": 0}
    logs: list[str] = []

    rc = run_telemetry_demo(
        capture_factory=lambda *_a: fake_cap,
        imshow_fn=lambda _name, _img: None,
        wait_key_fn=lambda _delay: keys.pop(0),
        destroy_windows_fn=lambda: destroyed.__setitem__("count", destroyed["count"] + 1),
        clock_ns=clock,
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 0
    assert fake_cap.reads == 3
    assert fake_cap.released is True
    assert destroyed["count"] == 1
    assert len(logs) == 1
    assert "n=2" in logs[0]


def test_sen_t07_demo_camera_loss_fails_closed_and_releases_resources() -> None:
    clock = _FakeClockNs()
    frame = _make_bgr_frame(480, 640)
    fake_cap = _FakeCapture(frame=frame, max_reads=2, read_cost_ms=16.0, clock=clock)
    logs: list[str] = []
    destroyed = {"count": 0}

    rc = run_telemetry_demo(
        capture_factory=lambda *_a: fake_cap,
        imshow_fn=lambda _name, _img: None,
        wait_key_fn=lambda _delay: -1,
        destroy_windows_fn=lambda: destroyed.__setitem__("count", destroyed["count"] + 1),
        clock_ns=clock,
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 1
    assert fake_cap.released is True
    assert destroyed["count"] == 1
    assert any("CAMERA_LOST" in msg for msg in logs)


def test_demo_rejects_negative_simulate_delay() -> None:
    with pytest.raises(ValueError, match="simulate_delay_ms"):
        run_telemetry_demo(simulate_delay_ms=-1.0)


def test_cli_module_execution_emits_no_runpy_runtime_warning() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "atlas_assist.ui.telemetry_hud",
            "--help",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr
