"""Phase 2 Integration & Verification: Mathematical invariance of HandNormalizer."""

from __future__ import annotations

import numpy as np
import pytest

from atlas_assist.contracts import HandLandmarks
from atlas_assist.geometry.hand_normalizer import HandNormalizer


def _synthetic_3d_hand() -> np.ndarray:
    """Create a realistic 21-point 3D hand posture with non-zero curl and z-depth."""
    coords = np.array(
        [
            [0.50, 0.78, 0.00],   # 0: WRIST
            [0.45, 0.72, -0.02],  # 1: THUMB_CMC
            [0.41, 0.65, -0.03],  # 2: THUMB_MCP
            [0.39, 0.59, -0.04],  # 3: THUMB_IP
            [0.42, 0.54, -0.05],  # 4: THUMB_TIP (partially curved inward)
            [0.46, 0.59, -0.01],  # 5: INDEX_MCP
            [0.45, 0.49, -0.02],  # 6: INDEX_PIP
            [0.46, 0.42, -0.03],  # 7: INDEX_DIP
            [0.47, 0.37, -0.04],  # 8: INDEX_TIP
            [0.50, 0.58, 0.00],   # 9: MIDDLE_MCP (palm_scale = 0.20)
            [0.50, 0.48, -0.01],  # 10: MIDDLE_PIP
            [0.52, 0.43, -0.03],  # 11: MIDDLE_DIP
            [0.53, 0.40, -0.05],  # 12: MIDDLE_TIP
            [0.54, 0.60, 0.01],   # 13: RING_MCP
            [0.55, 0.53, -0.01],  # 14: RING_PIP
            [0.55, 0.56, -0.04],  # 15: RING_DIP
            [0.54, 0.61, -0.06],  # 16: RING_TIP (curled)
            [0.58, 0.63, 0.02],   # 17: PINKY_MCP
            [0.60, 0.57, 0.00],   # 18: PINKY_PIP
            [0.59, 0.60, -0.03],  # 19: PINKY_DIP
            [0.58, 0.64, -0.05],  # 20: PINKY_TIP (curled)
        ],
        dtype=np.float32,
    )
    return coords


def _make_landmarks(coords: np.ndarray) -> HandLandmarks:
    return HandLandmarks(
        frame_id=42,
        timestamp=123.456,
        detected=True,
        handedness="Right",
        confidence=0.98,
        coords_norm=coords,
    )


@pytest.mark.parametrize(
    "offset",
    [
        (-0.35, -0.30, 0.00),
        (0.32, -0.25, 0.05),
        (-0.20, 0.18, -0.10),
        (0.25, 0.15, 0.12),
    ],
)
def test_phase2_translation_invariance_within_1e4(
    offset: tuple[float, float, float],
) -> None:
    normalizer = HandNormalizer()
    base_coords = _synthetic_3d_hand()
    base_feat = normalizer.extract(_make_landmarks(base_coords))
    assert base_feat is not None

    shifted_coords = base_coords + np.array(offset, dtype=np.float32)
    shifted_feat = normalizer.extract(_make_landmarks(shifted_coords))
    assert shifted_feat is not None

    assert shifted_feat.palm_scale == pytest.approx(base_feat.palm_scale, abs=1e-4)
    assert shifted_feat.pinch_ratio == pytest.approx(base_feat.pinch_ratio, abs=1e-4)
    assert np.allclose(shifted_feat.rel_coords, base_feat.rel_coords, atol=1e-4)
    for finger, base_angle in base_feat.finger_curl_angles.items():
        assert shifted_feat.finger_curl_angles[finger] == pytest.approx(base_angle, abs=1e-4)


@pytest.mark.parametrize("scale", [0.5, 2.5])
def test_phase2_uniform_scale_invariance_within_1e4(scale: float) -> None:
    normalizer = HandNormalizer()
    base_coords = _synthetic_3d_hand()
    base_feat = normalizer.extract(_make_landmarks(base_coords))
    assert base_feat is not None

    # Uniformly scale around wrist L_0 (simulating 30 cm vs. 80 cm camera distance)
    wrist = base_coords[0:1]
    scaled_coords = wrist + (base_coords - wrist) * np.float32(scale)
    scaled_feat = normalizer.extract(_make_landmarks(scaled_coords))
    assert scaled_feat is not None

    assert scaled_feat.palm_scale == pytest.approx(base_feat.palm_scale * scale, abs=1e-4)
    assert scaled_feat.pinch_ratio == pytest.approx(base_feat.pinch_ratio, abs=1e-4)
    assert np.allclose(scaled_feat.rel_coords, base_feat.rel_coords, atol=1e-4)
    for finger, base_angle in base_feat.finger_curl_angles.items():
        assert scaled_feat.finger_curl_angles[finger] == pytest.approx(base_angle, abs=1e-4)
