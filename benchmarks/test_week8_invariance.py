"""Week 8 Live Distance-Invariance Test: 30 cm to 75 cm hand scaling check.

Displays live ``palm_scale``, ``pinch_ratio``, and 5 ``finger_curl_angles``
while moving your hand closer and farther from the webcam to verify
translation and scale invariance.

Usage:
    python benchmarks/test_week8_invariance.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional, Sequence

import cv2

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_assist.geometry.hand_normalizer import HandNormalizer  # noqa: E402
from atlas_assist.sensing.landmark_extractor import (  # noqa: E402
    LandmarkExtractor,
    draw_landmarks_overlay,
)
from atlas_assist.sensing.threaded_camera import ThreadedCamera  # noqa: E402
from atlas_assist.ui.telemetry_hud import TelemetryHUD  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run live Week 8 geometric invariance inspection."""
    parser = argparse.ArgumentParser(
        description="Week 8 Live Distance-Invariance Test (HandNormalizer)"
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional path to local hand_landmarker.task",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="Optional run duration in seconds (0 = run until q/ESC)",
    )
    parser.add_argument("--no-flip", action="store_true", help="Disable horizontal mirroring")
    args = parser.parse_args(argv)

    window_name = "ATLAS-Assist Week 8 — Geometric Invariance"
    hud = TelemetryHUD(alpha=0.1)
    normalizer = HandNormalizer()
    last_seen_id = -1

    with (
        ThreadedCamera(camera_index=args.camera_index, flip_horizontal=not args.no_flip) as cam,
        LandmarkExtractor(model_path=args.model_path) as extractor,
    ):
        start_s = time.monotonic()
        try:
            while True:
                if args.duration_s > 0.0 and (time.monotonic() - start_s) >= args.duration_s:
                    break

                if not cam.wait_for_next_frame(last_seen_id=last_seen_id, timeout_s=0.1):
                    if cam.camera_lost:
                        print(f"[ERROR] Camera lost: {cam.fault_reason}")
                        break
                    continue

                frame = cam.read_latest(last_seen_id=last_seen_id)
                if frame is None:
                    continue
                last_seen_id = frame.frame_id

                landmarks = extractor.process(frame)
                features = normalizer.extract(landmarks)

                vis = draw_landmarks_overlay(frame.bgr, landmarks, copy=True)
                if features is not None:
                    angles = features.finger_curl_angles
                    status = (
                        f"palm={features.palm_scale:.3f} | pinch={features.pinch_ratio:.2f}"
                    )
                    vis = hud.draw(vis, extra_status=status)

                    lines = [
                        f"palm_scale : {features.palm_scale:.4f}",
                        f"pinch_ratio: {features.pinch_ratio:.3f}",
                        f"thumb : {angles['thumb']:5.1f} deg",
                        f"index : {angles['index']:5.1f} deg",
                        f"middle: {angles['middle']:5.1f} deg",
                        f"ring  : {angles['ring']:5.1f} deg",
                        f"pinky : {angles['pinky']:5.1f} deg",
                    ]
                    cv2.rectangle(vis, (10, 62), (255, 222), (15, 23, 42), -1)
                    for row_idx, line in enumerate(lines):
                        cv2.putText(
                            vis,
                            line,
                            (18, 84 + row_idx * 21),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.52,
                            (226, 232, 240),
                            1,
                            cv2.LINE_AA,
                        )
                else:
                    vis = hud.draw(vis, extra_status="No hand detected")

                cv2.imshow(window_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
