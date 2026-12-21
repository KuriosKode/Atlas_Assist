"""Week 7 Demo: ThreadedCamera -> LandmarkExtractor -> TelemetryHUD.

Runs live 21-point 3D hand landmark extraction using Subsystem 1A + Subsystem 1B
and reports average/p95/p99 inference latency (ms) and effective FPS on exit.

Usage:
    python benchmarks/demo_week7_landmarks.py --model-path models/hand_landmarker.task
    python benchmarks/demo_week7_landmarks.py --headless --duration-s 10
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

from atlas_assist.sensing.landmark_extractor import (  # noqa: E402
    LandmarkExtractor,
    draw_landmarks_overlay,
)
from atlas_assist.sensing.threaded_camera import ThreadedCamera  # noqa: E402
from atlas_assist.ui.telemetry_hud import (  # noqa: E402
    TelemetryHUD,
    compute_latency_stats,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the Week 7 live landmark extraction benchmark demo."""
    parser = argparse.ArgumentParser(
        description="Week 7 Demo: ThreadedCamera -> LandmarkExtractor -> TelemetryHUD"
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to local MediaPipe hand_landmarker.task model file",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="Optional run duration in seconds (0 = run until q/ESC)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable skeleton overlay and cv2.imshow for pure inference benchmarking",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal webcam mirroring",
    )
    parser.add_argument(
        "--inference-scale",
        type=float,
        default=1.0,
        help="Optional downscale factor in (0.0, 1.0] prior to MediaPipe inference (default: 1.0)",
    )
    args = parser.parse_args(argv)

    window_name = "ATLAS-Assist Week 7 — 3D Hand Landmarks"
    hud = TelemetryHUD(alpha=0.1)
    inference_latencies_ms: list[float] = []
    detected_frames = 0
    processed_frames = 0
    last_seen_id = -1

    with (
        ThreadedCamera(
            camera_index=args.camera_index,
            flip_horizontal=not args.no_flip,
        ) as cam,
        LandmarkExtractor(
            num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
            inference_scale=args.inference_scale,
            model_path=args.model_path,
        ) as extractor,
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

                t0_ns = time.perf_counter_ns()
                landmarks = extractor.process(frame)
                infer_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

                inference_latencies_ms.append(infer_ms)
                processed_frames += 1
                if landmarks.detected:
                    detected_frames += 1

                if not args.headless:
                    vis = draw_landmarks_overlay(frame.bgr, landmarks, copy=True)
                    status = (
                        f"MP: {infer_ms:.1f}ms | {landmarks.handedness} "
                        f"({landmarks.confidence:.2f})"
                        if landmarks.detected
                        else f"MP: {infer_ms:.1f}ms | No hand"
                    )
                    vis = hud.draw(vis, extra_status=status)
                    cv2.imshow(window_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                else:
                    hud.tick()
        except KeyboardInterrupt:
            pass
        finally:
            if not args.headless:
                cv2.destroyAllWindows()

    elapsed_s = max(time.monotonic() - start_s, 1e-6)
    avg_fps = processed_frames / elapsed_s
    print("\n=== Week 7 LandmarkExtractor Summary ===")
    print(f"Inference scale         : {args.inference_scale:.2f}")
    print(f"Processed unique frames : {processed_frames}")
    print(f"Hand detected frames    : {detected_frames}")
    print(f"Elapsed time (s)        : {elapsed_s:.2f}")
    print(f"Average FPS             : {avg_fps:.2f}")
    if inference_latencies_ms:
        stats = compute_latency_stats(inference_latencies_ms)
        print(
            f"Inference latency (ms)  : mean={stats.mean_ms:.2f}  "
            f"p95={stats.p95_ms:.2f}  p99={stats.p99_ms:.2f}  max={stats.max_ms:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
