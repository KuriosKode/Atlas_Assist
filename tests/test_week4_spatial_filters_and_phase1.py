"""Week 4 & Phase 1 Integration deterministic unit tests.

Covers:
- `atlas_assist/sensing/spatial_filters.py`:
  - `GaussianBlur`, `medianBlur`, `bilateralFilter`, and `Raw` across kernels (3, 5, 9)
  - Strict `uint8` preservation, noise-variance attenuation, and read-only source safety (R05)
  - Invalid kernel size and invalid tensor rejection (R08, SEN-T10)
  - 200-frame benchmark engine & 3.0 ms budget classification
  - Side-by-side preview keyboard toggles (`1`, `2`, `3`, `4`, `k`, `q`, `ESC`) and cleanup
- `benchmarks/verify_phase1.py`:
  - `ThreadedCamera` + `TelemetryHUD` integration gate pass & fail-closed low-FPS detection
  - Zero duplicate `frame_id`s and zero dangling threads (`SEN-T04`, `SEN-T08`, `UI-T05`)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np
import pytest

from atlas_assist.sensing.spatial_filters import (
    BENCHMARK_FILTERS,
    KERNEL_SIZES,
    SpatialFilterMode,
    apply_spatial_filter,
    benchmark_spatial_filters_on_camera,
    build_side_by_side_preview,
    format_spatial_filter_report,
    run_spatial_filters_app,
    validate_kernel_size,
)
from atlas_assist.sensing.threaded_camera import ThreadedCamera
from benchmarks.verify_phase1 import (
    format_phase1_report,
    run_phase1_verification,
)


class _FastSyntheticCapture:
    """High-rate thread-safe synthetic camera for fast deterministic W04/Phase1 tests."""

    def __init__(
        self,
        height: int = 120,
        width: int = 160,
        interval_s: float = 0.002,
    ) -> None:
        rng = np.random.default_rng(202604)
        self._base = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
        self._interval_s = interval_s
        self._seq = 0
        self.released = False
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: float(width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(height),
            cv2.CAP_PROP_FPS: 60.0,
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
        self._seq = (self._seq + 1) % 250
        frame = self._base.copy()
        frame[0, 0, 0] = np.uint8(self._seq)
        return True, frame

    def release(self) -> None:
        self.released = True


def _make_noisy_readonly_bgr(height: int = 240, width: int = 320) -> np.ndarray:
    """Create a synthetic noisy uint8 BGR frame locked read-only like `CameraFrame.bgr`."""
    rng = np.random.default_rng(404)
    base = np.full((height, width, 3), 128, dtype=np.int16)
    noise = rng.integers(-60, 61, size=(height, width, 3), dtype=np.int16)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    img.flags.writeable = False
    return img


# ---------------------------------------------------------------------------
# Spatial Filter Math, Immutability (R05), and Dtype Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", list(SpatialFilterMode))
@pytest.mark.parametrize("kernel_size", KERNEL_SIZES)
def test_spatial_filters_preserve_uint8_and_accept_readonly_input(
    mode: SpatialFilterMode, kernel_size: int
) -> None:
    noisy = _make_noisy_readonly_bgr(120, 160)
    snapshot = noisy.copy()

    out = apply_spatial_filter(noisy, mode=mode, kernel_size=kernel_size)

    assert out.shape == noisy.shape
    assert out.dtype == np.uint8
    assert out.flags.writeable is True
    assert np.shares_memory(noisy, out) is False
    assert np.array_equal(noisy, snapshot)

    if mode is SpatialFilterMode.RAW:
        assert np.array_equal(out, noisy)
    else:
        # Smoothing filters must reduce high-frequency random noise variance.
        assert float(np.var(out.astype(np.float32))) < float(
            np.var(noisy.astype(np.float32))
        )


def test_larger_gaussian_kernel_attenuates_noise_more_than_smaller_kernel() -> None:
    noisy = _make_noisy_readonly_bgr(120, 160)
    g3 = apply_spatial_filter(noisy, SpatialFilterMode.GAUSSIAN, 3)
    g9 = apply_spatial_filter(noisy, SpatialFilterMode.GAUSSIAN, 9)
    assert float(np.var(g9.astype(np.float32))) < float(np.var(g3.astype(np.float32)))


# ---------------------------------------------------------------------------
# Negative & Boundary Validation (R08, SEN-T10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_k", [-3, 0, 1, 2, 4, 8, True, False, 3.5, "5"])
def test_invalid_kernel_sizes_rejected(bad_k: Any) -> None:
    with pytest.raises(ValueError, match="INVALID_KERNEL"):
        validate_kernel_size(bad_k)


def test_invalid_filter_mode_and_invalid_frames_rejected() -> None:
    valid_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="INVALID_FILTER"):
        apply_spatial_filter(valid_bgr, "gaussian", 3)  # type: ignore[arg-type]

    bad_float = np.zeros((64, 64, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="INVALID_FRAME"):
        apply_spatial_filter(bad_float, SpatialFilterMode.GAUSSIAN, 3)


# ---------------------------------------------------------------------------
# Benchmark Engine, Budget Classification, and Interactive Preview Lifecycle
# ---------------------------------------------------------------------------


def test_benchmark_spatial_filters_on_threaded_camera_and_report_formatting() -> None:
    fast_cap = _FastSyntheticCapture(height=120, width=160, interval_s=0.001)
    fake_t = [0]

    def step_clock_ns() -> int:
        # Advance 1.0 ms per reading so every filter deterministically measures 1.0 ms <= 3.0 ms.
        fake_t[0] += 1_000_000
        return fake_t[0]

    with ThreadedCamera(
        width=160,
        height=120,
        capture_factory=lambda *_a: fast_cap,
        platform="win32",
    ) as cam:
        report = benchmark_spatial_filters_on_camera(
            cam,
            num_frames=12,
            warmup_frames=2,
            budget_ms=3.0,
            clock_ns=step_clock_ns,
        )

    assert report.unique_frames == 12
    assert len(report.entries) == len(BENCHMARK_FILTERS) * len(KERNEL_SIZES)
    assert all(e.stats_ms.count == 12 for e in report.entries)
    assert all(e.fits_budget is True for e in report.entries)

    formatted = format_spatial_filter_report(report)
    assert "GaussianBlur" in formatted
    assert "medianBlur" in formatted
    assert "bilateralFilter" in formatted
    assert "Fits <= 3.0 ms budget (9/9)" in formatted


def test_side_by_side_preview_and_keyboard_mode_toggles_clean_exit() -> None:
    fast_cap = _FastSyntheticCapture(height=120, width=160, interval_s=0.001)
    # Exercise keys: '2' Gaussian -> '3' Median -> '4' Bilateral -> 'k' kernel -> '1' Raw -> 'q' exit.
    keys = [ord("2"), ord("3"), ord("4"), ord("k"), ord("1"), ord("q")]
    rendered_shapes: list[tuple[int, ...]] = []
    logs: list[str] = []
    destroyed = {"count": 0}

    rc = run_spatial_filters_app(
        width=160,
        height=120,
        benchmark_frames=5,
        warmup_frames=1,
        enable_preview=True,
        capture_factory=lambda *_a: fast_cap,
        imshow_fn=lambda _name, canvas: rendered_shapes.append(canvas.shape),
        wait_key_fn=lambda _delay: keys.pop(0) if keys else 27,
        destroy_windows_fn=lambda: destroyed.__setitem__("count", destroyed["count"] + 1),
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 0
    assert fast_cap.released is True
    assert destroyed["count"] == 1
    assert len(rendered_shapes) == 6
    assert all(shape == (120, 320, 3) for shape in rendered_shapes)
    assert len(logs) == 1


def test_build_side_by_side_preview_rejects_mismatched_shapes() -> None:
    a = np.zeros((100, 100, 3), dtype=np.uint8)
    b = np.zeros((120, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape mismatch"):
        build_side_by_side_preview(a, b, SpatialFilterMode.RAW, 3, 0.0)


# ---------------------------------------------------------------------------
# Phase 1 Integration Verifier (`benchmarks/verify_phase1.py`)
# ---------------------------------------------------------------------------


def test_verify_phase1_passes_with_fast_camera_and_zero_dangling_threads() -> None:
    fast_cap = _FastSyntheticCapture(height=240, width=320, interval_s=0.004)
    res = run_phase1_verification(
        width=320,
        height=240,
        duration_s=0.25,
        warmup_frames=3,
        capture_factory=lambda *_a: fast_cap,
        target_platform="win32",
    )

    assert res.overall_smoke_passed is True
    assert res.fps_smoke_passed is True
    assert res.read_smoke_passed is True
    assert res.read_target_passed is True
    assert res.no_duplicates_passed is True
    assert res.duplicate_frame_ids == 0
    assert res.clean_shutdown_passed is True
    assert res.dangling_threads == 0
    assert fast_cap.released is True

    text = format_phase1_report(res)
    assert "OVERALL PHASE 1 GATE           : PASS" in text


def test_verify_phase1_truthfully_fails_gate_when_camera_fps_below_smoke_threshold() -> None:
    # 90 ms frame interval (~11 FPS) must NOT claim fake Phase 1 28 FPS pass (UI-T05, R23).
    slow_cap = _FastSyntheticCapture(height=120, width=160, interval_s=0.090)
    res = run_phase1_verification(
        width=160,
        height=120,
        duration_s=0.25,
        warmup_frames=1,
        capture_factory=lambda *_a: slow_cap,
        target_platform="win32",
    )

    assert res.fps_smoke_passed is False
    assert res.overall_smoke_passed is False
    assert res.no_duplicates_passed is True
    assert res.clean_shutdown_passed is True


@pytest.mark.parametrize(
    "cmd_args",
    [
        ["-m", "atlas_assist.sensing.spatial_filters", "--help"],
        [
            str(
                Path(__file__).resolve().parents[1]
                / "benchmarks"
                / "verify_phase1.py"
            ),
            "--help",
        ],
    ],
)
def test_week4_and_phase1_cli_entrypoints_emit_no_runtime_warnings(
    cmd_args: list[str],
) -> None:
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", *cmd_args],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr
