"""Week 8 deterministic unit tests: HandNormalizer geometry & edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from atlas_assist.contracts import HandLandmarks, NormalizedHandFeatures
from atlas_assist.geometry.hand_normalizer import HandNormalizer


def _make_open_hand_coords() -> np.ndarray:
    """Create a canonical 21-point synthetic open hand in normalized coordinates."""
    coords = np.zeros((21, 3), dtype=np.float32)
    # Wrist
    coords[0] = [0.50, 0.80, 0.00]
    # Thumb (CMC, MCP, IP, TIP) - straight
    coords[1] = [0.46, 0.74, -0.01]
    coords[2] = [0.42, 0.68, -0.02]
    coords[3] = [0.38, 0.62, -0.03]
    coords[4] = [0.34, 0.56, -0.04]
    # Index (MCP, PIP, DIP, TIP) - straight up
    coords[5] = [0.46, 0.60, 0.00]
    coords[6] = [0.46, 0.50, 0.00]
    coords[7] = [0.46, 0.42, 0.00]
    coords[8] = [0.46, 0.34, 0.00]
    # Middle (MCP, PIP, DIP, TIP) - straight up (palm_scale = ||L_9 - L_0|| = 0.20)
    coords[9] = [0.50, 0.60, 0.00]
    coords[10] = [0.50, 0.49, 0.00]
    coords[11] = [0.50, 0.40, 0.00]
    coords[12] = [0.50, 0.31, 0.00]
    # Ring - straight up
    coords[13] = [0.54, 0.61, 0.00]
    coords[14] = [0.54, 0.51, 0.00]
    coords[15] = [0.54, 0.43, 0.00]
    coords[16] = [0.54, 0.35, 0.00]
    # Pinky - straight up
    coords[17] = [0.58, 0.63, 0.00]
    coords[18] = [0.58, 0.55, 0.00]
    coords[19] = [0.58, 0.49, 0.00]
    coords[20] = [0.58, 0.43, 0.00]
    return coords


def _wrap_landmarks(coords: np.ndarray | None, detected: bool = True) -> HandLandmarks:
    return HandLandmarks(
        frame_id=1,
        timestamp=2.5,
        detected=detected,
        handedness="Right" if detected else "None",
        confidence=0.95 if detected else 0.0,
        coords_norm=coords,
    )


def test_hand_normalizer_returns_none_when_not_detected_or_degenerate() -> None:
    normalizer = HandNormalizer()
    assert normalizer.extract(_wrap_landmarks(None, detected=False)) is None

    # Degenerate zero palm scale (L_9 == L_0)
    coords = _make_open_hand_coords()
    coords[9] = coords[0]
    assert normalizer.extract(_wrap_landmarks(coords)) is None

    # Non-finite coordinates
    coords_nan = _make_open_hand_coords()
    coords_nan[8, 0] = np.nan
    assert normalizer.extract(_wrap_landmarks(coords_nan)) is None


def test_hand_normalizer_straight_vs_curled_angles_and_pinch_ratio() -> None:
    normalizer = HandNormalizer()
    coords = _make_open_hand_coords()
    features = normalizer.extract(_wrap_landmarks(coords))

    assert isinstance(features, NormalizedHandFeatures)
    assert features.rel_coords.shape == (21, 3)
    assert np.allclose(features.rel_coords[0], [0.0, 0.0, 0.0])
    assert np.isclose(features.palm_scale, 0.20, atol=1e-6)
    assert np.isclose(np.linalg.norm(features.rel_coords[9]), 1.0, atol=1e-6)

    for finger, angle in features.finger_curl_angles.items():
        assert angle == pytest.approx(0.0, abs=1e-3), f"{finger} should be straight"

    expected_pinch = float(np.linalg.norm(coords[4] - coords[8]) / 0.20)
    assert features.pinch_ratio == pytest.approx(expected_pinch, abs=1e-5)

    # Curl index finger 180 degrees back onto MCP and pinch thumb to index
    curled = coords.copy()
    curled[8] = [0.46, 0.60, 0.00]  # PIP (0.50) -> TIP (0.60) points opposite to MCP (0.60) -> PIP (0.50)
    curled[4] = curled[8]
    curled_features = normalizer.extract(_wrap_landmarks(curled))
    assert curled_features is not None
    assert curled_features.finger_curl_angles["index"] == pytest.approx(180.0, abs=1e-3)
    assert curled_features.pinch_ratio == pytest.approx(0.0, abs=1e-6)


def test_hand_normalizer_translation_and_scale_invariance() -> None:
    normalizer = HandNormalizer()
    base = _make_open_hand_coords()
    base[8] = [0.48, 0.54, -0.02]  # Add a bent index angle for non-trivial comparison
    f_base = normalizer.extract(_wrap_landmarks(base))
    assert f_base is not None

    translated = base + np.array([-0.25, 0.12, 0.07], dtype=np.float32)
    f_trans = normalizer.extract(_wrap_landmarks(translated))
    assert f_trans is not None

    scaled = base * 2.5
    f_scaled = normalizer.extract(_wrap_landmarks(scaled))
    assert f_scaled is not None

    for other in (f_trans, f_scaled):
        assert np.allclose(other.rel_coords, f_base.rel_coords, atol=1e-4)
        assert other.pinch_ratio == pytest.approx(f_base.pinch_ratio, abs=1e-4)
        for finger in f_base.finger_curl_angles:
            assert other.finger_curl_angles[finger] == pytest.approx(
                f_base.finger_curl_angles[finger], abs=1e-4
            )
