"""Week 16: Core 4-month MVP integration entrypoint for ATLAS-Assist.

Orchestrates all 5 subsystems in a real-time loop:
    ThreadedCamera -> LandmarkExtractor -> OneEuroFilterND -> HandNormalizer
    -> GestureClassifier -> ReliabilityStateMachine + OSContextMonitor
    -> ActionDispatcher -> StatusOverlay
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from atlas_assist.contracts import (
    CameraFrame,
    GesturePrediction,
    GestureType,
    HandLandmarks,
    OSContext,
    StateSnapshot,
)
from atlas_assist.core.state_machine import ReliabilityStateMachine
from atlas_assist.dispatch.sendinput_dispatcher import ActionDispatcher
from atlas_assist.filtering.one_euro_filter import OneEuroFilterND
from atlas_assist.geometry.hand_normalizer import HandNormalizer
from atlas_assist.gestures.classifier import GestureClassifier
from atlas_assist.os_context.window_monitor import OSContextMonitor
from atlas_assist.sensing.landmark_extractor import (
    LandmarkExtractor,
    draw_landmarks_overlay,
)
from atlas_assist.sensing.threaded_camera import ThreadedCamera
from atlas_assist.ui.status_overlay import StatusOverlay

logger = logging.getLogger(__name__)

WINDOW_TITLE = "ATLAS-Assist MVP"
DEFAULT_PROFILES_PATH = (
    Path(__file__).resolve().parent / "profiles" / "default_profiles.json"
)


@dataclass(frozen=True)
class AtlasConfig:
    """Runtime configuration for the ATLAS-Assist MVP loop."""

    dry_run: bool = False
    headless: bool = False
    mini_hud: bool = False
    min_cutoff: float = 1.0
    beta: float = 0.05
    camera_index: int = 0
    profiles_path: Path = DEFAULT_PROFILES_PATH
    max_frames: int = 0


def parse_args(argv: Optional[Sequence[str]] = None) -> AtlasConfig:
    """Parse CLI flags into an AtlasConfig."""
    parser = argparse.ArgumentParser(
        description="ATLAS-Assist: 5-subsystem assistive gesture control MVP."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Disable OS SendInput keystrokes/clicks and log actions safely.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the OpenCV webcam preview window.",
    )
    parser.add_argument(
        "--mini-hud",
        action="store_true",
        help="Show only the compact StatusOverlay bar without the full webcam feed.",
    )
    parser.add_argument(
        "--min-cutoff",
        type=float,
        default=1.0,
        help="One Euro Filter min_cutoff in Hz (default: 1.0).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.05,
        help="One Euro Filter speed coefficient beta (default: 0.05).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera device index (default: 0).",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        default=DEFAULT_PROFILES_PATH,
        help="Path to JSON app gesture profiles.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame cap for automated runs (0 = unlimited).",
    )
    ns = parser.parse_args(argv)
    return AtlasConfig(
        dry_run=bool(ns.dry_run),
        headless=bool(ns.headless),
        mini_hud=bool(ns.mini_hud),
        min_cutoff=float(ns.min_cutoff),
        beta=float(ns.beta),
        camera_index=int(ns.camera_index),
        profiles_path=Path(ns.profiles),
        max_frames=int(ns.max_frames),
    )


class AtlasPipeline:
    """Stateful 5-subsystem frame processor for ATLAS-Assist."""

    def __init__(
        self,
        extractor: LandmarkExtractor,
        euro_filter: OneEuroFilterND,
        normalizer: HandNormalizer,
        classifier: GestureClassifier,
        state_machine: ReliabilityStateMachine,
        dispatcher: ActionDispatcher,
        dry_run: bool = False,
    ) -> None:
        self.extractor = extractor
        self.euro_filter = euro_filter
        self.normalizer = normalizer
        self.classifier = classifier
        self.state_machine = state_machine
        self.dispatcher = dispatcher
        self.dry_run = dry_run
        self.last_command: str = ""

    def step(
        self, frame: CameraFrame, context: OSContext
    ) -> tuple[StateSnapshot, Optional[HandLandmarks]]:
        """Process one CameraFrame through all subsystems and dispatch if triggered."""
        landmarks = self.extractor.process(frame)

        filtered_landmarks: Optional[HandLandmarks] = None
        hand_detected = False
        pred = GesturePrediction(
            timestamp=landmarks.timestamp,
            gesture=GestureType.NONE,
            confidence=0.0,
            pointer_xy=(0.0, 0.0),
        )

        if landmarks.detected and landmarks.coords_norm is not None:
            filtered_coords = self.euro_filter.filter(
                landmarks.coords_norm, landmarks.timestamp
            )
            filtered_landmarks = replace(landmarks, coords_norm=filtered_coords)
            features = self.normalizer.extract(filtered_landmarks)
            if features is not None:
                pred = self.classifier.predict(features, filtered_coords)
                hand_detected = True
        else:
            self.euro_filter.reset()
            self.classifier.reset()

        snapshot = self.state_machine.update(pred, hand_detected=hand_detected)
        if snapshot.triggered_action is not None:
            self.last_command = self.dispatcher.dispatch(
                snapshot.triggered_action,
                context,
                dry_run=self.dry_run,
            )

        return snapshot, filtered_landmarks


def run_atlas(config: AtlasConfig) -> int:
    """Run the live ATLAS-Assist loop with guaranteed thread cleanup on exit."""
    camera = ThreadedCamera(camera_index=config.camera_index)
    context_monitor = OSContextMonitor(poll_interval_s=0.150)
    extractor = LandmarkExtractor()
    euro_filter = OneEuroFilterND(min_cutoff=config.min_cutoff, beta=config.beta)
    normalizer = HandNormalizer()
    classifier = GestureClassifier()
    state_machine = ReliabilityStateMachine()
    dispatcher = ActionDispatcher(config.profiles_path)
    overlay = StatusOverlay()

    pipeline = AtlasPipeline(
        extractor=extractor,
        euro_filter=euro_filter,
        normalizer=normalizer,
        classifier=classifier,
        state_machine=state_machine,
        dispatcher=dispatcher,
        dry_run=config.dry_run,
    )

    last_frame_id = -1
    processed_frames = 0
    ema_fps = 0.0
    prev_loop_ts = time.perf_counter()

    camera.start()
    context_monitor.start()
    try:
        while True:
            if config.max_frames > 0 and processed_frames >= config.max_frames:
                break
            if camera.camera_lost:
                logger.error("Camera lost: %s", camera.fault_reason)
                break

            if not camera.wait_for_next_frame(last_seen_id=last_frame_id, timeout_s=0.1):
                continue
            frame = camera.read_latest(last_seen_id=last_frame_id)
            if frame is None:
                continue
            last_frame_id = frame.frame_id

            t0 = time.perf_counter()
            context = context_monitor.get_context()
            snapshot, filtered_landmarks = pipeline.step(frame, context)
            t1 = time.perf_counter()

            latency_ms = (t1 - t0) * 1000.0
            dt = max(t1 - prev_loop_ts, 1e-6)
            prev_loop_ts = t1
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if processed_frames == 0 else (0.15 * inst_fps + 0.85 * ema_fps)
            processed_frames += 1

            if not config.headless:
                if config.mini_hud:
                    vis = np.zeros(
                        (overlay.bar_height, frame.bgr.shape[1], 3),
                        dtype=np.uint8,
                    )
                else:
                    vis = frame.bgr.copy()
                    if filtered_landmarks is not None:
                        draw_landmarks_overlay(vis, filtered_landmarks)
                vis = overlay.draw(
                    vis,
                    snapshot=snapshot,
                    context=context,
                    fps=ema_fps,
                    latency_ms=latency_ms,
                    last_command=pipeline.last_command,
                    dry_run=config.dry_run,
                )
                cv2.imshow(WINDOW_TITLE, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C); shutting down cleanly.")
    finally:
        camera.stop()
        context_monitor.stop()
        extractor.close()
        if not config.headless:
            cv2.destroyAllWindows()

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ATLAS-Assist."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = parse_args(argv)
    return run_atlas(config)


if __name__ == "__main__":
    raise SystemExit(main())
