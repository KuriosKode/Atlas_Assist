"""Week 8: Scale- and translation-invariant 3D hand geometric normalizer.

Transforms raw MediaPipe normalized image coordinates ``HandLandmarks`` into
wrist-centered, palm-scale-normalized ``NormalizedHandFeatures`` with 3D
vector dot-product finger flexion angles and thumb-index pinch ratio.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from atlas_assist.contracts import HandLandmarks, NormalizedHandFeatures

# MediaPipe 21-landmark indices
WRIST_IDX = 0
MIDDLE_MCP_IDX = 9
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8

# Finger joint triplets/quads for 3D flexion angle calculation:
# - Thumb uses CMC (1) -> MCP (2) and IP (3) -> TIP (4)
# - Main fingers use MCP -> PIP and PIP -> TIP
FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


def _vector_angle_deg(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-6) -> float:
    """Return angle in degrees in [0.0, 180.0] between two 3D vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < eps or n2 < eps:
        return 0.0
    cos_theta = float(np.dot(v1, v2) / (n1 * n2))
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


class HandNormalizer:
    """Converts ``HandLandmarks`` into translation- and scale-invariant features."""

    def __init__(self, eps: float = 1e-6) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}")
        self._eps = float(eps)

    def extract(self, landmarks: HandLandmarks) -> Optional[NormalizedHandFeatures]:
        """Extract normalized hand geometry features from ``HandLandmarks``.

        Args:
            landmarks: ``HandLandmarks`` contract from Subsystem 1B (or filtered).

        Returns:
            ``NormalizedHandFeatures`` when a valid hand is present and
            ``palm_scale >= eps``, or ``None`` otherwise.
        """
        if not landmarks.detected or landmarks.coords_norm is None:
            return None

        coords = np.asarray(landmarks.coords_norm, dtype=np.float64)
        if coords.shape != (21, 3) or not np.all(np.isfinite(coords)):
            return None

        # 1. Translation invariance: center at wrist L_0
        rel = coords - coords[WRIST_IDX]

        # 2. Scale invariance: normalize by palm reference length ||L_9 - L_0||
        palm_scale = float(np.linalg.norm(coords[MIDDLE_MCP_IDX] - coords[WRIST_IDX]))
        if palm_scale < self._eps:
            return None

        rel_coords = (rel / palm_scale).astype(np.float32)

        # 3. 3D vector dot-product flexion angles (0 deg = straight, 180 deg = curled)
        finger_curl_angles: dict[str, float] = {
            "thumb": _vector_angle_deg(
                rel[2] - rel[1],  # CMC -> MCP
                rel[4] - rel[3],  # IP -> TIP
                eps=self._eps,
            ),
            "index": _vector_angle_deg(
                rel[6] - rel[5],  # MCP -> PIP
                rel[8] - rel[6],  # PIP -> TIP
                eps=self._eps,
            ),
            "middle": _vector_angle_deg(
                rel[10] - rel[9],   # MCP -> PIP
                rel[12] - rel[10],  # PIP -> TIP
                eps=self._eps,
            ),
            "ring": _vector_angle_deg(
                rel[14] - rel[13],  # MCP -> PIP
                rel[16] - rel[14],  # PIP -> TIP
                eps=self._eps,
            ),
            "pinky": _vector_angle_deg(
                rel[18] - rel[17],  # MCP -> PIP
                rel[20] - rel[18],  # PIP -> TIP
                eps=self._eps,
            ),
        }

        # 4. Normalized thumb-index pinch ratio: ||L_4 - L_8|| / palm_scale
        pinch_ratio = float(
            np.linalg.norm(coords[THUMB_TIP_IDX] - coords[INDEX_TIP_IDX]) / palm_scale
        )

        return NormalizedHandFeatures(
            timestamp=landmarks.timestamp,
            rel_coords=rel_coords,
            palm_scale=palm_scale,
            finger_curl_angles=finger_curl_angles,
            pinch_ratio=pinch_ratio,
        )
