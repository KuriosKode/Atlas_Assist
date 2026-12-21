"""Design-only contract reference; not installed or runtime tested."""
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional
import numpy as np

class GestureType(Enum):
    NONE = auto()
    CLOSED_FIST = auto()
    OPEN_PALM = auto()
    INDEX_POINT = auto()
    THUMB_INDEX_PINCH = auto()
    VICTORY_V = auto()

class SystemState(Enum):
    IDLE = auto()
    ARMED = auto()
    ACTUATED = auto()
    COOLDOWN = auto()

@dataclass(frozen=True)
class CameraFrame:
    frame_id: int
    timestamp: float
    bgr: np.ndarray
    rgb: np.ndarray

@dataclass(frozen=True)
class HandLandmarks:
    frame_id: int
    timestamp: float
    detected: bool
    handedness: str
    confidence: float
    coords_norm: Optional[np.ndarray]

@dataclass(frozen=True)
class NormalizedHandFeatures:
    timestamp: float
    rel_coords: np.ndarray
    palm_scale: float
    finger_curl_angles: dict[str, float]
    pinch_ratio: float

@dataclass(frozen=True)
class GesturePrediction:
    timestamp: float
    gesture: GestureType
    confidence: float
    pointer_xy: tuple[float, float]

@dataclass(frozen=True)
class StateSnapshot:
    state: SystemState
    active_gesture: GestureType
    gate_progress: float
    persistence_progress: float
    triggered_action: Optional[GestureType]

@dataclass(frozen=True)
class OSContext:
    exe_name: str
    window_title: str
    hwnd: int

# Proposed safety additions; approve before integration.
@dataclass(frozen=True)
class ActionIntent:
    event_id: int
    frame_id: int
    timestamp: float
    hwnd: int
    pid: int
    action: str

@dataclass(frozen=True)
class DispatchResult:
    event_id: int
    status: str
    accepted_count: int
    reason: str
