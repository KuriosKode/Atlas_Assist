"""Week 7 deterministic unit tests: Subsystem 1B LandmarkExtractor & overlay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas_assist.contracts import CameraFrame, HandLandmarks
from atlas_assist.sensing.landmark_extractor import (
    LandmarkExtractor,
    draw_landmarks_overlay,
    resolve_hand_landmarker_model_path,
)


@dataclass
class _FakeLandmark:
    x: float
    y: float
    z: float


@dataclass
class _FakeCategory:
    category_name: str
    score: float


@dataclass
class _FakeTasksResult:
    hand_landmarks: list[list[_FakeLandmark]]
    handedness: list[list[_FakeCategory]]


class _FakeTasksBackend:
    """Deterministic fake MediaPipe Tasks backend for unit testing."""

    def __init__(self, *, detect_hand: bool = True) -> None:
        self.detect_hand = detect_hand
        self.seen_timestamps_ms: list[int] = []
        self.last_rgb_ref: Any = None
        self.last_rgb_shape: tuple[int, ...] = ()
        self.closed = False

    def detect(self, rgb_contig: np.ndarray, timestamp_ms: int) -> _FakeTasksResult:
        assert rgb_contig.flags["C_CONTIGUOUS"]
        self.last_rgb_ref = rgb_contig
        self.last_rgb_shape = rgb_contig.shape
        self.seen_timestamps_ms.append(timestamp_ms)
        if not self.detect_hand:
            return _FakeTasksResult(hand_landmarks=[], handedness=[])

        landmarks = [
            _FakeLandmark(x=0.1 + 0.02 * i, y=0.2 + 0.01 * i, z=-0.01 * i)
            for i in range(21)
        ]
        return _FakeTasksResult(
            hand_landmarks=[landmarks],
            handedness=[[_FakeCategory(category_name="Right", score=0.93)]],
        )

    def close(self) -> None:
        self.closed = True


def _make_frame(frame_id: int = 1, timestamp: float = 10.0) -> CameraFrame:
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    return CameraFrame(frame_id=frame_id, timestamp=timestamp, bgr=bgr, rgb=rgb)


def test_landmark_extractor_returns_valid_hand_landmarks() -> None:
    backend = _FakeTasksBackend(detect_hand=True)
    with LandmarkExtractor(backend=backend) as extractor:
        frame = _make_frame(frame_id=7, timestamp=12.345)
        out = extractor.process(frame)

    assert isinstance(out, HandLandmarks)
    assert out.frame_id == 7
    assert out.timestamp == 12.345
    assert out.detected is True
    assert out.handedness == "Right"
    assert np.isclose(out.confidence, 0.93)
    assert out.coords_norm is not None
    assert out.coords_norm.shape == (21, 3)
    assert out.coords_norm.dtype == np.float32
    assert np.isclose(out.coords_norm[0, 0], 0.1, atol=1e-6)
    assert backend.closed is True


def test_landmark_extractor_handles_no_hand_detected() -> None:
    backend = _FakeTasksBackend(detect_hand=False)
    with LandmarkExtractor(backend=backend) as extractor:
        out = extractor.process(_make_frame(frame_id=3, timestamp=1.5))

    assert out.frame_id == 3
    assert out.detected is False
    assert out.handedness == "None"
    assert out.confidence == 0.0
    assert out.coords_norm is None


def test_landmark_extractor_enforces_strictly_monotonic_timestamp_ms() -> None:
    backend = _FakeTasksBackend(detect_hand=True)
    with LandmarkExtractor(backend=backend) as extractor:
        extractor.process(_make_frame(frame_id=1, timestamp=5.000))
        extractor.process(_make_frame(frame_id=2, timestamp=5.000))
        extractor.process(_make_frame(frame_id=3, timestamp=4.999))

    assert backend.seen_timestamps_ms == [5000, 5001, 5002]


def test_resolve_model_path_raises_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATLAS_HAND_LANDMARKER_MODEL", raising=False)
    missing = tmp_path / "missing.task"
    with pytest.raises(FileNotFoundError, match="hand_landmarker.task"):
        resolve_hand_landmarker_model_path(search_paths=[missing])


def test_resolve_model_path_finds_local_file(tmp_path: Path) -> None:
    model_file = tmp_path / "hand_landmarker.task"
    model_file.write_bytes(b"fake-task-bytes")
    resolved = resolve_hand_landmarker_model_path(model_file)
    assert resolved == model_file.resolve()


def test_draw_landmarks_overlay_does_not_mutate_when_copy_true() -> None:
    frame = _make_frame()
    original = frame.bgr.copy()
    coords = np.linspace(0.2, 0.8, 63, dtype=np.float32).reshape(21, 3)
    hl = HandLandmarks(
        frame_id=1,
        timestamp=1.0,
        detected=True,
        handedness="Left",
        confidence=0.88,
        coords_norm=coords,
    )

    drawn = draw_landmarks_overlay(frame.bgr, hl, copy=True)
    assert np.array_equal(frame.bgr, original)
    assert not np.array_equal(drawn, original)

    no_hand = HandLandmarks(
        frame_id=2,
        timestamp=1.1,
        detected=False,
        handedness="None",
        confidence=0.0,
        coords_norm=None,
    )
    untouched = draw_landmarks_overlay(frame.bgr, no_hand, copy=True)
    assert np.array_equal(untouched, original)


def test_landmark_extractor_rejects_invalid_config_and_closed_use() -> None:
    with pytest.raises(ValueError, match="num_hands"):
        LandmarkExtractor(num_hands=0, backend=_FakeTasksBackend())
    with pytest.raises(ValueError, match="inference_scale"):
        LandmarkExtractor(inference_scale=0.0, backend=_FakeTasksBackend())
    with pytest.raises(ValueError, match="inference_scale"):
        LandmarkExtractor(inference_scale=1.25, backend=_FakeTasksBackend())
    with pytest.raises(ValueError, match="min_detection_confidence"):
        LandmarkExtractor(min_detection_confidence=1.2, backend=_FakeTasksBackend())

    ext = LandmarkExtractor(backend=_FakeTasksBackend())
    ext.close()
    with pytest.raises(RuntimeError, match="closed"):
        ext.process(_make_frame())


def test_landmark_extractor_zero_copy_at_full_scale_and_downscales_when_configured() -> None:
    backend_full = _FakeTasksBackend(detect_hand=True)
    frame = _make_frame()
    with LandmarkExtractor(inference_scale=1.0, backend=backend_full) as ext_full:
        ext_full.process(frame)
    assert backend_full.last_rgb_shape == (480, 640, 3)
    assert np.shares_memory(frame.rgb, backend_full.last_rgb_ref)

    backend_scaled = _FakeTasksBackend(detect_hand=True)
    with LandmarkExtractor(inference_scale=0.75, backend=backend_scaled) as ext_scaled:
        out = ext_scaled.process(frame)
    assert backend_scaled.last_rgb_shape == (360, 480, 3)
    assert out.coords_norm is not None
    assert out.coords_norm.shape == (21, 3)
    assert out.coords_norm.dtype == np.float32
