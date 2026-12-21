"""Week 1 deterministic unit tests: image tensors, color spaces, ROI slicing, and lifecycle.

Maps to TEST_PLAN.md:
- SEN-T01: ROI shape and zero-copy memory sharing
- SEN-T02: BGR-to-RGB/HSV conversion without source buffer mutation or float64 casts
- SEN-T03: Camera backend fallback and actual resolution reporting (deterministic adapter)
- SEN-T07: Camera handle and window cleanup on normal exit and fault
- SEN-T10: Invalid frames and invalid ROI dimensions blocked
- UI-T02 : Clean keyboard exit on 'q' and ESC (27)
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import gc
import subprocess
import sys
import tracemalloc
from typing import Any, Optional

import cv2
import numpy as np
import pytest

from atlas_assist.contracts import CameraFrame
from atlas_assist.sensing.frame_inspector import (
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_ROI_SIZE,
    build_diagnostic_grid,
    compute_centered_roi_bounds,
    convert_roi_color_spaces,
    inspect_frame,
    open_camera_with_fallback,
    run_frame_inspector,
    slice_centered_roi,
    summarize_tensors,
)


def _make_synthetic_bgr(
    height: int = DEFAULT_FRAME_HEIGHT,
    width: int = DEFAULT_FRAME_WIDTH,
    seed: int = 202601,
) -> np.ndarray:
    """Create a deterministic uint8 BGR frame with distinct per-channel values."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    # Stamp deterministic sentinel values inside the centered ROI for exact channel checks.
    frame[height // 2, width // 2] = np.array([17, 129, 241], dtype=np.uint8)
    return frame


class _FakeCapture:
    """Deterministic fake cv2.VideoCapture adapter for lifecycle and fallback tests."""

    def __init__(
        self,
        opened: bool = True,
        frames: Optional[list[tuple[bool, Optional[np.ndarray]]]] = None,
    ) -> None:
        self._opened = opened
        self._frames = list(frames) if frames is not None else []
        self.props: dict[int, float] = {}
        self.released: bool = False
        self.read_calls: int = 0

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        self.read_calls += 1
        if not self._frames:
            return False, None
        return self._frames.pop(0)

    def release(self) -> None:
        self.released = True


# ---------------------------------------------------------------------------
# SEN-T01: Centered ROI shape, coordinates, and zero-copy memory sharing
# ---------------------------------------------------------------------------


def test_sen_t01_centered_roi_shape_and_zero_copy_memory_sharing() -> None:
    frame_bgr = _make_synthetic_bgr(480, 640)
    roi_bgr = slice_centered_roi(frame_bgr, roi_height=400, roi_width=400)

    assert roi_bgr.shape == (400, 400, 3)
    assert roi_bgr.dtype == np.uint8
    assert np.shares_memory(frame_bgr, roi_bgr) is True
    assert np.array_equal(roi_bgr, frame_bgr[40:440, 120:520])


def test_sen_t01_exact_boundary_roi_400x400_shares_memory() -> None:
    frame_bgr = _make_synthetic_bgr(400, 400)
    bounds = compute_centered_roi_bounds(400, 400, 400, 400)
    roi_bgr = slice_centered_roi(frame_bgr, 400, 400)

    assert bounds == (0, 0, 400, 400)
    assert roi_bgr.shape == (400, 400, 3)
    assert np.shares_memory(frame_bgr, roi_bgr) is True


# ---------------------------------------------------------------------------
# SEN-T02: BGR-to-RGB / HSV conversion, channel swap, no mutation, no float64
# ---------------------------------------------------------------------------


def test_sen_t02_bgr_to_rgb_swaps_channels_without_mutating_source() -> None:
    frame_bgr = _make_synthetic_bgr(480, 640)
    original_snapshot = frame_bgr.copy()

    roi_bgr = slice_centered_roi(frame_bgr)
    roi_rgb, roi_hsv = convert_roi_color_spaces(roi_bgr)

    # Channel 0 (B) and Channel 2 (R) must swap; Channel 1 (G) must match identically.
    assert roi_rgb.shape == (400, 400, 3)
    assert roi_rgb.dtype == np.uint8
    assert np.array_equal(roi_rgb[:, :, 0], roi_bgr[:, :, 2])
    assert np.array_equal(roi_rgb[:, :, 1], roi_bgr[:, :, 1])
    assert np.array_equal(roi_rgb[:, :, 2], roi_bgr[:, :, 0])

    # Converted buffers must NOT alias or mutate the original BGR buffer.
    assert np.shares_memory(frame_bgr, roi_rgb) is False
    assert np.shares_memory(frame_bgr, roi_hsv) is False

    roi_rgb[:] = 0
    roi_hsv[:] = 255
    assert np.array_equal(frame_bgr, original_snapshot)


def test_sen_t02_diagnostic_grid_preserves_uint8_and_does_not_mutate_frame() -> None:
    frame_bgr = _make_synthetic_bgr(480, 640)
    original_snapshot = frame_bgr.copy()

    inspection = inspect_frame(frame_bgr)
    summary = summarize_tensors(inspection)
    grid = build_diagnostic_grid(inspection)

    # Verify strict uint8 across all tensors (zero implicit float64 conversions).
    for tensor in (
        inspection.frame_bgr,
        inspection.roi_bgr,
        inspection.roi_rgb,
        inspection.roi_hsv,
        inspection.hue_channel,
        inspection.value_channel,
        grid,
    ):
        assert tensor.dtype == np.uint8

    assert grid.shape == (960, 1280, 3)
    assert summary.frame_shape == (480, 640, 3)
    assert summary.roi_shape == (400, 400, 3)
    assert summary.dtype == "uint8"
    assert summary.shares_memory is True
    assert 0 <= summary.pixel_min <= summary.pixel_max <= 255

    # Drawing ROI rectangle and headers on diagnostic grid must never mutate frame_bgr.
    assert np.array_equal(frame_bgr, original_snapshot)


def test_sen_t02_repeated_inspection_has_no_memory_leak() -> None:
    frame_bgr = _make_synthetic_bgr(480, 640)

    # Warm up OpenCV / NumPy allocators before measuring steady-state retention.
    for _ in range(5):
        insp = inspect_frame(frame_bgr)
        _ = build_diagnostic_grid(insp)
    gc.collect()

    tracemalloc.start()
    try:
        snapshot_before = tracemalloc.take_snapshot()
        for _ in range(60):
            insp = inspect_frame(frame_bgr)
            grid = build_diagnostic_grid(insp)
            assert grid.dtype == np.uint8
            del insp, grid
        gc.collect()
        snapshot_after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    retained_bytes = sum(
        stat.size_diff for stat in snapshot_after.compare_to(snapshot_before, "lineno")
    )
    # Steady-state retained Python allocation growth across 60 frames must stay negligible (<64 KiB;
    # a single leaked 960x1280x3 grid would retain 3.68 MiB).
    assert retained_bytes < 65_536


# ---------------------------------------------------------------------------
# SEN-T10: Invalid input and boundary rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_frame",
    [
        None,
        [[1, 2, 3]],
        np.zeros((480, 640), dtype=np.uint8),  # 2D grayscale
        np.zeros((480, 640, 4), dtype=np.uint8),  # 4-channel BGRA
        np.zeros((480, 640, 3), dtype=np.float64),  # implicit float64 rejected
        np.zeros((480, 640, 3), dtype=np.float32),  # float32 rejected
        np.zeros((0, 640, 3), dtype=np.uint8),  # empty height
    ],
)
def test_sen_t10_invalid_frames_rejected(bad_frame: Any) -> None:
    with pytest.raises(ValueError, match="INVALID_FRAME"):
        slice_centered_roi(bad_frame)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("frame_shape", "roi_h", "roi_w"),
    [
        ((240, 320, 3), 400, 400),  # frame smaller than ROI
        ((480, 399, 3), 400, 400),  # width 1 px short
        ((480, 640, 3), 0, 400),  # zero ROI height
        ((480, 640, 3), 400, -8),  # negative ROI width
    ],
)
def test_sen_t10_invalid_roi_bounds_rejected(
    frame_shape: tuple[int, int, int], roi_h: int, roi_w: int
) -> None:
    frame = np.zeros(frame_shape, dtype=np.uint8)
    with pytest.raises(ValueError, match="INVALID_ROI"):
        inspect_frame(frame, roi_height=roi_h, roi_width=roi_w)


# ---------------------------------------------------------------------------
# SEN-T03, SEN-T07, UI-T02: Camera backend fallback, clean exit, fault cleanup
# ---------------------------------------------------------------------------


def test_sen_t03_windows_dshow_fallback_to_default_releases_failed_handle() -> None:
    created: list[tuple[tuple[Any, ...], _FakeCapture]] = []

    def fake_factory(*args: Any) -> _FakeCapture:
        # First call on win32 passes (camera_index, cv2.CAP_DSHOW); fail it.
        if len(args) == 2 and args[1] == cv2.CAP_DSHOW:
            cap = _FakeCapture(opened=False)
        else:
            cap = _FakeCapture(opened=True)
        created.append((args, cap))
        return cap

    cap, backend = open_camera_with_fallback(
        camera_index=0,
        width=640,
        height=480,
        capture_factory=fake_factory,
        platform="win32",
    )

    assert backend == "DEFAULT"
    assert len(created) == 2
    assert created[0][1].released is True
    assert cap is created[1][1]
    assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 640.0
    assert cap.props[cv2.CAP_PROP_FRAME_HEIGHT] == 480.0


def test_sen_t07_open_camera_total_failure_releases_all_handles() -> None:
    handles: list[_FakeCapture] = []

    def failing_factory(*_args: Any) -> _FakeCapture:
        cap = _FakeCapture(opened=False)
        handles.append(cap)
        return cap

    with pytest.raises(RuntimeError, match="CAMERA_LOST"):
        open_camera_with_fallback(
            camera_index=0,
            capture_factory=failing_factory,
            platform="win32",
        )

    assert len(handles) == 2
    assert all(h.released for h in handles)


@pytest.mark.parametrize("exit_key", [ord("q"), 27])
def test_ui_t02_and_sen_t07_clean_exit_on_q_or_esc_prints_once_and_releases(
    exit_key: int,
) -> None:
    f1 = _make_synthetic_bgr(480, 640, seed=1)
    f2 = _make_synthetic_bgr(480, 640, seed=2)
    fake_cap = _FakeCapture(opened=True, frames=[(True, f1), (True, f2)])
    keys = [-1, exit_key]
    logs: list[str] = []
    shown_shapes: list[tuple[int, ...]] = []
    destroyed = {"count": 0}

    rc = run_frame_inspector(
        capture_factory=lambda *_a: fake_cap,
        imshow_fn=lambda _name, img: shown_shapes.append(img.shape),
        wait_key_fn=lambda _delay: keys.pop(0),
        destroy_windows_fn=lambda: destroyed.__setitem__("count", destroyed["count"] + 1),
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 0
    assert fake_cap.read_calls == 2
    assert fake_cap.released is True
    assert destroyed["count"] == 1
    assert shown_shapes == [(960, 1280, 3), (960, 1280, 3)]
    # Startup tensor diagnostic must print exactly once.
    assert len(logs) == 1
    assert "roi_shares_memory : True" in logs[0]
    assert "dtype             : uint8" in logs[0]
    assert "actual_resolution : 640x480" in logs[0]


def test_sen_t07_camera_loss_mid_stream_fails_closed_and_releases_resources() -> None:
    f1 = _make_synthetic_bgr(480, 640, seed=11)
    fake_cap = _FakeCapture(opened=True, frames=[(True, f1), (False, None)])
    logs: list[str] = []
    destroyed = {"count": 0}

    rc = run_frame_inspector(
        capture_factory=lambda *_a: fake_cap,
        imshow_fn=lambda _name, _img: None,
        wait_key_fn=lambda _delay: -1,
        destroy_windows_fn=lambda: destroyed.__setitem__("count", destroyed["count"] + 1),
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 1
    assert fake_cap.released is True
    assert destroyed["count"] == 1
    assert any("CAMERA_LOST" in msg for msg in logs)


def test_sen_t03_undersized_hardware_resolution_fails_closed_with_actual_shape() -> None:
    small_frame = _make_synthetic_bgr(240, 320, seed=99)
    fake_cap = _FakeCapture(opened=True, frames=[(True, small_frame)])
    logs: list[str] = []

    rc = run_frame_inspector(
        roi_size=400,
        capture_factory=lambda *_a: fake_cap,
        imshow_fn=lambda _name, _img: None,
        wait_key_fn=lambda _delay: -1,
        destroy_windows_fn=lambda: None,
        output_fn=logs.append,
        platform="win32",
    )

    assert rc == 1
    assert fake_cap.released is True
    assert any("(240, 320, 3)" in msg for msg in logs)


# ---------------------------------------------------------------------------
# Contract immutability check (Phase 1 CameraFrame)
# ---------------------------------------------------------------------------


def test_camera_frame_contract_is_frozen() -> None:
    bgr = _make_synthetic_bgr(480, 640)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    frame = CameraFrame(frame_id=1, timestamp=12.5, bgr=bgr, rgb=rgb)

    assert frame.frame_id == 1
    assert frame.timestamp == 12.5
    with pytest.raises(FrozenInstanceError):
        frame.frame_id = 2  # type: ignore[misc]


def test_cli_module_execution_emits_no_runpy_runtime_warning() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "atlas_assist.sensing.frame_inspector",
            "--help",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr

