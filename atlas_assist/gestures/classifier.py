"""Week 11 & Week 12: Low-strain 5-gesture geometric classifier with hysteresis.

Classifies normalized 3D hand geometry features into the 5 ergonomic gestures
(CLOSED_FIST, OPEN_PALM, INDEX_POINT, THUMB_INDEX_PINCH, VICTORY_V) or NONE
for ambiguous transitional postures, with dual-threshold hysteresis to prevent
boundary flicker and margin-based confidence in [0.0, 1.0].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from atlas_assist.contracts import (
    GesturePrediction,
    GestureType,
    NormalizedHandFeatures,
)

INDEX_TIP_IDX: int = 8
MIDDLE_TIP_IDX: int = 12
PALM_CENTER_IDX: int = 9


@dataclass(frozen=True)
class ClassifierThresholds:
    """Geometric decision thresholds and hysteresis deadbands for 5 gestures."""

    extended_max_deg: float = 45.0
    curled_min_deg: float = 100.0
    fist_curled_min_deg: float = 110.0
    thumb_tucked_min_deg: float = 35.0
    curl_hysteresis_deg: float = 12.0

    pinch_enter_max: float = 0.20
    pinch_exit_min: float = 0.26
    pinch_relaxed_max_deg: float = 75.0

    victory_sep_enter_min: float = 0.25
    victory_sep_exit_min: float = 0.20


def _margin_below(value: float, threshold: float, scale: float) -> float:
    """Return normalized [0.0, 1.0] margin for ``value < threshold``."""
    return float(np.clip((threshold - value) / scale, 0.0, 1.0))


def _margin_above(value: float, threshold: float, scale: float) -> float:
    """Return normalized [0.0, 1.0] margin for ``value > threshold``."""
    return float(np.clip((value - threshold) / scale, 0.0, 1.0))


def _combine_margins(margins: list[float]) -> float:
    """Map condition margins in [0, 1] to a heuristic confidence in [0.5, 1.0]."""
    if not margins:
        return 0.0
    min_m = min(margins)
    mean_m = sum(margins) / len(margins)
    return float(np.clip(0.5 + 0.5 * (0.6 * min_m + 0.4 * mean_m), 0.0, 1.0))


class GestureClassifier:
    """Rule-based geometric classifier with dual-threshold hysteresis."""

    def __init__(
        self,
        thresholds: ClassifierThresholds = ClassifierThresholds(),
        pointer_source: Literal["L_8", "L_9"] = "L_8",
    ) -> None:
        if pointer_source not in ("L_8", "L_9"):
            raise ValueError(f"pointer_source must be 'L_8' or 'L_9', got {pointer_source!r}")
        self.thresholds = thresholds
        self.pointer_source = pointer_source
        self._pointer_idx = INDEX_TIP_IDX if pointer_source == "L_8" else PALM_CENTER_IDX
        self._prev_gesture: GestureType = GestureType.NONE

    @property
    def prev_gesture(self) -> GestureType:
        """Most recently predicted gesture (used for hysteresis state)."""
        return self._prev_gesture

    def reset(self) -> None:
        """Reset hysteresis state to NONE (call on tracking loss)."""
        self._prev_gesture = GestureType.NONE

    def predict(
        self,
        features: NormalizedHandFeatures,
        filtered_coords: np.ndarray,
    ) -> GesturePrediction:
        """Classify normalized hand features and attach filtered pointer_xy.

        Args:
            features: ``NormalizedHandFeatures`` from ``HandNormalizer``.
            filtered_coords: 1€-filtered ``(21, 3)`` landmark array.

        Returns:
            ``GesturePrediction`` contract with gesture, confidence, and pointer_xy.
        """
        coords = np.asarray(filtered_coords, dtype=np.float32)
        if coords.shape != (21, 3) or not np.all(np.isfinite(coords)):
            raise ValueError(
                f"filtered_coords must be a finite (21, 3) array, got shape {coords.shape}."
            )

        pointer_xy = (
            float(coords[self._pointer_idx, 0]),
            float(coords[self._pointer_idx, 1]),
        )

        angles = features.finger_curl_angles
        thumb = float(angles["thumb"])
        index = float(angles["index"])
        middle = float(angles["middle"])
        ring = float(angles["ring"])
        pinky = float(angles["pinky"])
        pinch = float(features.pinch_ratio)
        th = self.thresholds
        prev = self._prev_gesture
        hyst = th.curl_hysteresis_deg

        # 1. THUMB_INDEX_PINCH (dual-threshold pinch hysteresis: enter <0.20, exit >0.26)
        in_pinch = prev == GestureType.THUMB_INDEX_PINCH
        pinch_limit = th.pinch_exit_min if in_pinch else th.pinch_enter_max
        relaxed_limit = th.pinch_relaxed_max_deg + (hyst if in_pinch else 0.0)
        if (
            pinch <= pinch_limit
            and middle <= relaxed_limit
            and ring <= relaxed_limit
            and pinky <= relaxed_limit
        ):
            margins = [
                _margin_below(pinch, pinch_limit, 0.12),
                _margin_below(middle, relaxed_limit, 30.0),
                _margin_below(ring, relaxed_limit, 30.0),
                _margin_below(pinky, relaxed_limit, 30.0),
            ]
            self._prev_gesture = GestureType.THUMB_INDEX_PINCH
            return GesturePrediction(
                timestamp=features.timestamp,
                gesture=GestureType.THUMB_INDEX_PINCH,
                confidence=_combine_margins(margins),
                pointer_xy=pointer_xy,
            )

        # 2. CLOSED_FIST (Engagement Gate, 12 deg curl deadband)
        in_fist = prev == GestureType.CLOSED_FIST
        fist_min = th.fist_curled_min_deg - (hyst if in_fist else 0.0)
        thumb_min = th.thumb_tucked_min_deg - (hyst if in_fist else 0.0)
        if (
            index > fist_min
            and middle > fist_min
            and ring > fist_min
            and pinky > fist_min
            and thumb > thumb_min
        ):
            margins = [
                _margin_above(index, fist_min, 35.0),
                _margin_above(middle, fist_min, 35.0),
                _margin_above(ring, fist_min, 35.0),
                _margin_above(pinky, fist_min, 35.0),
                _margin_above(thumb, thumb_min, 35.0),
            ]
            self._prev_gesture = GestureType.CLOSED_FIST
            return GesturePrediction(
                timestamp=features.timestamp,
                gesture=GestureType.CLOSED_FIST,
                confidence=_combine_margins(margins),
                pointer_xy=pointer_xy,
            )

        # 3. OPEN_PALM (12 deg curl deadband)
        in_palm = prev == GestureType.OPEN_PALM
        palm_ext_max = th.extended_max_deg + (hyst if in_palm else 0.0)
        if (
            thumb < palm_ext_max
            and index < palm_ext_max
            and middle < palm_ext_max
            and ring < palm_ext_max
            and pinky < palm_ext_max
        ):
            margins = [
                _margin_below(thumb, palm_ext_max, 25.0),
                _margin_below(index, palm_ext_max, 25.0),
                _margin_below(middle, palm_ext_max, 25.0),
                _margin_below(ring, palm_ext_max, 25.0),
                _margin_below(pinky, palm_ext_max, 25.0),
            ]
            self._prev_gesture = GestureType.OPEN_PALM
            return GesturePrediction(
                timestamp=features.timestamp,
                gesture=GestureType.OPEN_PALM,
                confidence=_combine_margins(margins),
                pointer_xy=pointer_xy,
            )

        # 4. VICTORY_V (12 deg curl deadband + separation hysteresis)
        in_victory = prev == GestureType.VICTORY_V
        v_ext_max = th.extended_max_deg + (hyst if in_victory else 0.0)
        v_curl_min = th.curled_min_deg - (hyst if in_victory else 0.0)
        v_sep_min = th.victory_sep_exit_min if in_victory else th.victory_sep_enter_min
        rel = np.asarray(features.rel_coords, dtype=np.float32)
        v_sep = float(np.linalg.norm(rel[INDEX_TIP_IDX] - rel[MIDDLE_TIP_IDX]))
        if (
            index < v_ext_max
            and middle < v_ext_max
            and ring > v_curl_min
            and pinky > v_curl_min
            and v_sep >= v_sep_min
        ):
            margins = [
                _margin_below(index, v_ext_max, 25.0),
                _margin_below(middle, v_ext_max, 25.0),
                _margin_above(ring, v_curl_min, 35.0),
                _margin_above(pinky, v_curl_min, 35.0),
                _margin_above(v_sep, v_sep_min, 0.25),
            ]
            self._prev_gesture = GestureType.VICTORY_V
            return GesturePrediction(
                timestamp=features.timestamp,
                gesture=GestureType.VICTORY_V,
                confidence=_combine_margins(margins),
                pointer_xy=pointer_xy,
            )

        # 5. INDEX_POINT (12 deg curl deadband)
        in_point = prev == GestureType.INDEX_POINT
        p_ext_max = th.extended_max_deg + (hyst if in_point else 0.0)
        p_curl_min = th.curled_min_deg - (hyst if in_point else 0.0)
        if (
            index < p_ext_max
            and middle > p_curl_min
            and ring > p_curl_min
            and pinky > p_curl_min
        ):
            margins = [
                _margin_below(index, p_ext_max, 25.0),
                _margin_above(middle, p_curl_min, 35.0),
                _margin_above(ring, p_curl_min, 35.0),
                _margin_above(pinky, p_curl_min, 35.0),
            ]
            self._prev_gesture = GestureType.INDEX_POINT
            return GesturePrediction(
                timestamp=features.timestamp,
                gesture=GestureType.INDEX_POINT,
                confidence=_combine_margins(margins),
                pointer_xy=pointer_xy,
            )

        # 6. NONE: ambiguous transitional posture
        self._prev_gesture = GestureType.NONE
        return GesturePrediction(
            timestamp=features.timestamp,
            gesture=GestureType.NONE,
            confidence=0.0,
            pointer_xy=pointer_xy,
        )
