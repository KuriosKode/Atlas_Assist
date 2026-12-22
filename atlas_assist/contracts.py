"""Typed inter-module contracts for ATLAS-Assist through Phase 4.

Later phase contracts remain deferred until their kickoffs per R03 and R22.
Note (R05): frozen=True prevents attribute rebinding; callers must treat ndarray
buffers and nested containers as read-only snapshots by contract.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    """Immutable-by-contract single camera frame snapshot.

    Attributes:
        frame_id: Monotonically increasing hardware frame identifier.
        timestamp: Acquisition completion timestamp from time.monotonic().
        bgr: Raw or horizontally mirrored OpenCV BGR image tensor (H, W, 3), uint8.
        rgb: Converted RGB image tensor (H, W, 3), uint8, matching bgr geometry.
    """

    frame_id: int
    timestamp: float
    bgr: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class HandLandmarks:
    """Immutable-by-contract 21-point 3D hand landmark snapshot from MediaPipe.

    Attributes:
        frame_id: Hardware frame identifier matching the source CameraFrame.
        timestamp: Monotonic acquisition timestamp matching the source CameraFrame.
        detected: True if a hand was detected in the frame, False otherwise.
        handedness: Detected hand label ("Left", "Right", or "None").
        confidence: Detection/handedness confidence score in [0.0, 1.0].
        coords_norm: Normalized (21, 3) float32 array in image [0, 1] x, y with
            relative depth z, or None when detected is False.
    """

    frame_id: int
    timestamp: float
    detected: bool
    handedness: str
    confidence: float
    coords_norm: Optional[np.ndarray]


@dataclass(frozen=True)
class NormalizedHandFeatures:
    """Immutable-by-contract translation- and scale-invariant hand geometry features.

    Attributes:
        timestamp: Monotonic timestamp matching the source HandLandmarks.
        rel_coords: Wrist-centered and palm-scale normalized (21, 3) coordinates.
        palm_scale: Euclidean norm ||L_9 - L_0|| in normalized landmark space.
        finger_curl_angles: Flexion angles in degrees for thumb, index, middle,
            ring, and pinky.
        pinch_ratio: Normalized thumb-index tip distance ||L_4 - L_8|| / palm_scale.
    """

    timestamp: float
    rel_coords: np.ndarray
    palm_scale: float
    finger_curl_angles: dict[str, float]
    pinch_ratio: float


class GestureType(Enum):
    """Low-strain 5-gesture vocabulary plus neutral state for ATLAS-Assist."""

    NONE = auto()
    CLOSED_FIST = auto()
    OPEN_PALM = auto()
    INDEX_POINT = auto()
    THUMB_INDEX_PINCH = auto()
    VICTORY_V = auto()


class SystemState(Enum):
    """High-level reliability state for gated assistive actions."""

    IDLE = auto()
    ARMED = auto()
    ACTUATED = auto()
    COOLDOWN = auto()


@dataclass(frozen=True)
class GesturePrediction:
    """Immutable-by-contract gesture classification and filtered pointer snapshot.

    Attributes:
        timestamp: Monotonic timestamp matching the source NormalizedHandFeatures.
        gesture: Classified GestureType from the 5-gesture vocabulary or NONE.
        confidence: Classification confidence score in [0.0, 1.0].
        pointer_xy: Filtered normalized (x, y) of index fingertip L_8 (or palm
            center L_9) for cursor tracking.
    """

    timestamp: float
    gesture: GestureType
    confidence: float
    pointer_xy: tuple[float, float]


@dataclass(frozen=True)
class StateSnapshot:
    """Immutable state/progress snapshot; action is set only on ACTUATED entry."""

    state: SystemState
    active_gesture: GestureType
    gate_progress: float
    persistence_progress: float
    triggered_action: Optional[GestureType]


@dataclass(frozen=True)
class OSContext:
    """Foreground identity; exe_name is lowercase for profile matching."""

    exe_name: str
    window_title: str
    hwnd: int
