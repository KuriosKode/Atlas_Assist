"""Subsystem 1B: MediaPipe 21-point 3D hand landmark extractor.

Supports both the MediaPipe Tasks API (``mediapipe.tasks.python.vision.HandLandmarker``,
used in MediaPipe 0.10+ / 1.x) and the legacy Solutions API (``mp.solutions.hands``)
when present, with automatic local ``.task`` model path discovery.

Strictly offline and CPU-only (R02): never downloads model weights at runtime.
Visualization is decoupled into ``draw_landmarks_overlay`` so headless production
pipelines spend zero CPU cycles drawing skeletons.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np

from atlas_assist.contracts import CameraFrame, HandLandmarks

# Standard 21-landmark MediaPipe hand skeleton topology (pairs of landmark indices).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm arch
    (5, 9), (9, 13), (13, 17),
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT / "models" / "hand_landmarker.task",
    _REPO_ROOT / "assets" / "hand_landmarker.task",
    _REPO_ROOT / "hand_landmarker.task",
)


def resolve_hand_landmarker_model_path(
    model_path: Optional[str | Path] = None,
    *,
    search_paths: Optional[Sequence[Path]] = None,
) -> Path:
    """Resolve an existing local ``hand_landmarker.task`` model file.

    Resolution order:
    1. Explicit ``model_path`` argument (if provided).
    2. ``ATLAS_HAND_LANDMARKER_MODEL`` environment variable (if set).
    3. Standard local repository paths (``models/``, ``assets/``, repo root).

    Raises:
        FileNotFoundError: If no local ``.task`` file exists.
    """
    if model_path is not None:
        candidate = Path(model_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"MediaPipe HandLandmarker model not found at '{candidate}'. "
            "Place a local 'hand_landmarker.task' file there (no automatic download per R02)."
        )

    env_path = os.environ.get("ATLAS_HAND_LANDMARKER_MODEL")
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"ATLAS_HAND_LANDMARKER_MODEL points to '{candidate}', which does not exist."
        )

    candidates = tuple(search_paths) if search_paths is not None else _DEFAULT_MODEL_CANDIDATES
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "No local MediaPipe 'hand_landmarker.task' model found. "
        f"Searched: [{searched}]. Download/place 'hand_landmarker.task' locally "
        "or pass model_path=... / set ATLAS_HAND_LANDMARKER_MODEL."
    )


@dataclass(frozen=True)
class _TasksBackend:
    """Wrapper around MediaPipe Tasks ``HandLandmarker``."""

    landmarker: Any

    def detect(self, rgb_contig: np.ndarray, timestamp_ms: int) -> Any:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self) -> None:
        if hasattr(self.landmarker, "close"):
            self.landmarker.close()


@dataclass(frozen=True)
class _SolutionsBackend:
    """Fallback wrapper around legacy ``mp.solutions.hands.Hands``."""

    hands: Any

    def detect(self, rgb_contig: np.ndarray, timestamp_ms: int) -> Any:
        _ = timestamp_ms
        return self.hands.process(rgb_contig)

    def close(self) -> None:
        if hasattr(self.hands, "close"):
            self.hands.close()


class LandmarkExtractor:
    """Subsystem 1B: 21-point 3D hand landmark extractor using MediaPipe Hands.

    Configured for single-hand assistive tracking (``num_hands=1``) with
    ``min_detection_confidence=0.7`` and ``min_tracking_confidence=0.6``.
    """

    def __init__(
        self,
        *,
        num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.6,
        min_presence_confidence: float = 0.6,
        inference_scale: float = 1.0,
        model_path: Optional[str | Path] = None,
        backend: Optional[Any] = None,
    ) -> None:
        if num_hands < 1:
            raise ValueError(f"num_hands must be >= 1, got {num_hands}")
        if not 0.0 < inference_scale <= 1.0:
            raise ValueError(f"inference_scale must be in (0.0, 1.0], got {inference_scale}")
        for name, val in (
            ("min_detection_confidence", min_detection_confidence),
            ("min_tracking_confidence", min_tracking_confidence),
            ("min_presence_confidence", min_presence_confidence),
        ):
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")

        self.num_hands = int(num_hands)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.min_presence_confidence = float(min_presence_confidence)
        self.inference_scale = float(inference_scale)
        self.model_path: Optional[Path] = None
        self._last_timestamp_ms: int = -1
        self._closed: bool = False

        if backend is not None:
            self._backend = backend
            self._api_mode = "custom"
        elif self._has_tasks_api():
            from mediapipe.tasks.python import BaseOptions, vision

            resolved = resolve_hand_landmarker_model_path(model_path)
            self.model_path = resolved
            base_options = BaseOptions(model_asset_path=str(resolved))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            landmarker = vision.HandLandmarker.create_from_options(options)
            self._backend = _TasksBackend(landmarker=landmarker)
            self._api_mode = "tasks"
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.num_hands,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._backend = _SolutionsBackend(hands=hands)
            self._api_mode = "solutions"
        else:
            raise RuntimeError(
                "Unsupported MediaPipe installation: neither Tasks HandLandmarker "
                "nor mp.solutions.hands is available."
            )

    @staticmethod
    def _has_tasks_api() -> bool:
        try:
            from mediapipe.tasks.python import vision
        except ImportError:
            return False
        return hasattr(vision, "HandLandmarker")

    @property
    def api_mode(self) -> str:
        """Active MediaPipe backend mode ('tasks', 'solutions', or 'custom')."""
        return self._api_mode

    def _next_monotonic_timestamp_ms(self, timestamp_s: float) -> int:
        ts_ms = int(round(timestamp_s * 1000.0))
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms
        return ts_ms

    def process(self, frame: CameraFrame) -> HandLandmarks:
        """Extract 21 3D normalized landmarks from a ``CameraFrame``.

        Args:
            frame: Immutable-by-contract ``CameraFrame`` with ``rgb`` tensor
                of shape ``(H, W, 3)`` and dtype ``uint8``.

        Returns:
            ``HandLandmarks`` contract with ``coords_norm`` of shape ``(21, 3)``
            and dtype ``float32`` when detected, or ``None`` otherwise.
        """
        if self._closed:
            raise RuntimeError("LandmarkExtractor has already been closed.")

        rgb = frame.rgb
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("INVALID_FRAME: frame.rgb must be a (H, W, 3) ndarray.")
        if rgb.dtype != np.uint8:
            raise ValueError(f"INVALID_FRAME: frame.rgb must be uint8, got {rgb.dtype}.")
        if rgb.shape[0] == 0 or rgb.shape[1] == 0:
            raise ValueError("INVALID_FRAME: frame.rgb has zero spatial dimension.")

        # Zero-copy when inference_scale == 1.0 and rgb is already C-contiguous.
        if self.inference_scale < 1.0:
            height, width = rgb.shape[:2]
            scaled_w = max(1, int(round(width * self.inference_scale)))
            scaled_h = max(1, int(round(height * self.inference_scale)))
            rgb_input = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
        elif rgb.flags["C_CONTIGUOUS"]:
            rgb_input = rgb
        else:
            rgb_input = np.ascontiguousarray(rgb)

        ts_ms = self._next_monotonic_timestamp_ms(frame.timestamp)
        result = self._backend.detect(rgb_input, ts_ms)

        return self._parse_result(frame=frame, result=result)

    def _parse_result(self, frame: CameraFrame, result: Any) -> HandLandmarks:
        # MediaPipe Tasks HandLandmarkerResult
        if hasattr(result, "hand_landmarks"):
            if not result.hand_landmarks:
                return HandLandmarks(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    detected=False,
                    handedness="None",
                    confidence=0.0,
                    coords_norm=None,
                )

            landmarks_list = result.hand_landmarks[0]
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmarks_list],
                dtype=np.float32,
            )
            handedness = "None"
            confidence = 1.0
            if getattr(result, "handedness", None) and result.handedness[0]:
                top = result.handedness[0][0]
                handedness = str(
                    getattr(top, "category_name", None)
                    or getattr(top, "display_name", None)
                    or "None"
                )
                confidence = float(getattr(top, "score", 1.0))

            return HandLandmarks(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                detected=True,
                handedness=handedness,
                confidence=confidence,
                coords_norm=coords,
            )

        # Legacy MediaPipe Solutions result
        multi_hand_landmarks = getattr(result, "multi_hand_landmarks", None)
        if not multi_hand_landmarks:
            return HandLandmarks(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                detected=False,
                handedness="None",
                confidence=0.0,
                coords_norm=None,
            )

        landmarks_list = multi_hand_landmarks[0].landmark
        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks_list],
            dtype=np.float32,
        )
        handedness = "None"
        confidence = 1.0
        multi_handedness = getattr(result, "multi_handedness", None)
        if multi_handedness:
            cls = multi_handedness[0].classification[0]
            handedness = str(cls.label)
            confidence = float(cls.score)

        return HandLandmarks(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            detected=True,
            handedness=handedness,
            confidence=confidence,
            coords_norm=coords,
        )

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if not self._closed:
            self._backend.close()
            self._closed = True

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def draw_landmarks_overlay(
    frame_bgr: np.ndarray,
    hand_landmarks: HandLandmarks,
    *,
    copy: bool = False,
) -> np.ndarray:
    """Draw 21-point hand skeleton overlay onto ``frame_bgr``.

    Kept separate from ``LandmarkExtractor.process()`` so headless runs spend
    zero CPU cycles rendering skeletons.

    Args:
        frame_bgr: Target ``(H, W, 3)`` ``uint8`` BGR frame.
        hand_landmarks: ``HandLandmarks`` contract from ``LandmarkExtractor``.
        copy: If True, draw on a copy of ``frame_bgr`` without mutating the input.

    Returns:
        BGR image with landmark overlay (if ``hand_landmarks.detected`` is True).
    """
    canvas = frame_bgr.copy() if copy else frame_bgr
    if not hand_landmarks.detected or hand_landmarks.coords_norm is None:
        return canvas

    height, width = canvas.shape[:2]
    coords = hand_landmarks.coords_norm
    pts: list[tuple[int, int]] = []
    for i in range(coords.shape[0]):
        px = int(np.clip(round(float(coords[i, 0]) * (width - 1)), 0, width - 1))
        py = int(np.clip(round(float(coords[i, 1]) * (height - 1)), 0, height - 1))
        pts.append((px, py))

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(canvas, pts[start_idx], pts[end_idx], (0, 220, 120), 2, cv2.LINE_AA)

    for idx, (px, py) in enumerate(pts):
        color = (0, 140, 255) if idx == 0 else (255, 255, 255)
        radius = 5 if idx in (0, 4, 8, 12, 16, 20) else 3
        cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)

    label = f"{hand_landmarks.handedness} ({hand_landmarks.confidence:.2f})"
    wrist_x, wrist_y = pts[0]
    cv2.putText(
        canvas,
        label,
        (max(8, wrist_x - 30), min(height - 12, wrist_y + 24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return canvas
