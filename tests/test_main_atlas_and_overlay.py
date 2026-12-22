"""Unit tests for Week 16: StatusOverlay and main_atlas.py integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_assist.contracts import (
    CameraFrame,
    GestureType,
    HandLandmarks,
    OSContext,
    StateSnapshot,
    SystemState,
)
from atlas_assist.core.state_machine import ReliabilityStateMachine
from atlas_assist.dispatch.sendinput_dispatcher import (
    ActionDispatcher,
    SendInputSynthesizer,
)
from atlas_assist.filtering.one_euro_filter import OneEuroFilterND
from atlas_assist.geometry.hand_normalizer import HandNormalizer
from atlas_assist.gestures.classifier import GestureClassifier
from atlas_assist.main_atlas import AtlasConfig, AtlasPipeline, parse_args, run_atlas
from atlas_assist.ui.status_overlay import STATE_COLORS_BGR, StatusOverlay

PROFILES_PATH = (
    Path(__file__).resolve().parents[1]
    / "atlas_assist"
    / "profiles"
    / "default_profiles.json"
)


def _make_camera_frame(frame_id: int, ts: float) -> CameraFrame:
    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr.setflags(write=False)
    rgb.setflags(write=False)
    return CameraFrame(frame_id=frame_id, timestamp=ts, bgr=bgr, rgb=rgb)


def _make_fist_coords() -> np.ndarray:
    """Construct synthetic (21, 3) landmarks matching CLOSED_FIST."""
    coords = np.zeros((21, 3), dtype=np.float32)
    coords[0] = [0.50, 0.80, 0.0]
    coords[9] = [0.50, 0.50, 0.0]  # palm_scale = 0.30
    # Thumb curled across palm
    coords[1] = [0.44, 0.72, 0.0]
    coords[2] = [0.42, 0.65, 0.0]
    coords[3] = [0.48, 0.64, 0.0]
    coords[4] = [0.54, 0.68, 0.0]
    # Four fingers tightly curled (>110 deg flexion)
    for mcp_idx, x in [(5, 0.44), (9, 0.50), (13, 0.55), (17, 0.60)]:
        coords[mcp_idx] = [x, 0.50, 0.0]
        coords[mcp_idx + 1] = [x, 0.42, 0.0]  # PIP up
        coords[mcp_idx + 2] = [x, 0.52, 0.0]  # DIP curled down
        coords[mcp_idx + 3] = [x, 0.58, 0.0]  # TIP curled down
    return coords


def _make_index_point_coords() -> np.ndarray:
    """Construct synthetic (21, 3) landmarks matching INDEX_POINT."""
    coords = _make_fist_coords()
    # Extend index finger straight upward (<45 deg flexion)
    coords[5] = [0.44, 0.50, 0.0]
    coords[6] = [0.44, 0.40, 0.0]
    coords[7] = [0.44, 0.30, 0.0]
    coords[8] = [0.44, 0.20, 0.0]
    return coords


def test_parse_args_supports_required_flags_and_defaults() -> None:
    cfg_default = parse_args([])
    assert cfg_default.dry_run is False
    assert cfg_default.headless is False
    assert cfg_default.mini_hud is False
    assert cfg_default.min_cutoff == pytest.approx(1.0)
    assert cfg_default.beta == pytest.approx(0.05)

    cfg = parse_args(
        ["--dry-run", "--headless", "--mini-hud", "--min-cutoff", "1.5", "--beta", "0.12"]
    )
    assert cfg.dry_run is True
    assert cfg.headless is True
    assert cfg.mini_hud is True
    assert cfg.min_cutoff == pytest.approx(1.5)
    assert cfg.beta == pytest.approx(0.12)


def test_status_overlay_renders_all_states_without_mutating_readonly_frame() -> None:
    overlay = StatusOverlay()
    readonly_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    readonly_bgr.setflags(write=False)
    ctx = OSContext(exe_name="chrome.exe", window_title="Test", hwnd=1)

    for state in SystemState:
        snap = StateSnapshot(
            state=state,
            active_gesture=GestureType.INDEX_POINT,
            gate_progress=0.75,
            persistence_progress=0.50,
            triggered_action=GestureType.INDEX_POINT if state is SystemState.ACTUATED else None,
        )
        out = overlay.draw(
            readonly_bgr,
            snapshot=snap,
            context=ctx,
            fps=30.0,
            latency_ms=8.5,
            last_command="[DRY_RUN] chrome.exe | INDEX_POINT -> Scroll down",
            dry_run=True,
        )
        assert out.shape == (480, 640, 3)
        assert out.dtype == np.uint8
        assert out is not readonly_bgr
        # Badge corner pixel at (12, 12) should match the state's BGR color
        assert tuple(int(c) for c in out[12, 12]) == STATE_COLORS_BGR[state]


def test_atlas_pipeline_step_end_to_end_arm_and_dispatch() -> None:
    fist = _make_fist_coords()
    point = _make_index_point_coords()
    current_coords: dict[str, object] = {"detected": True, "coords": fist}

    class FakeExtractor:
        def process(self, frame: CameraFrame) -> HandLandmarks:
            det = bool(current_coords["detected"])
            return HandLandmarks(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                detected=det,
                handedness="Right" if det else "None",
                confidence=0.95 if det else 0.0,
                coords_norm=current_coords["coords"] if det else None,  # type: ignore[arg-type]
            )

    sent_inputs: list[object] = []
    synth = SendInputSynthesizer(
        send_fn=lambda *ins: sent_inputs.extend(ins) or len(ins),
        hold_duration_s=0.0,
    )
    pipeline = AtlasPipeline(
        extractor=FakeExtractor(),  # type: ignore[arg-type]
        euro_filter=OneEuroFilterND(min_cutoff=1.0, beta=0.05),
        normalizer=HandNormalizer(),
        classifier=GestureClassifier(),
        state_machine=ReliabilityStateMachine(),
        dispatcher=ActionDispatcher(PROFILES_PATH, synthesizer=synth),
        dry_run=True,
    )
    ctx = OSContext(exe_name="chrome.exe", window_title="Browser", hwnd=99)

    # 1. Hold CLOSED_FIST for 500 ms -> ARMED
    pipeline.step(_make_camera_frame(1, 0.000), ctx)
    snap, _ = pipeline.step(_make_camera_frame(2, 0.510), ctx)
    assert snap.state is SystemState.ARMED

    # 2. Switch to INDEX_POINT at 30 FPS so 1€ filter converges and holds >= 160 ms
    current_coords["coords"] = point
    actuated_snap = None
    t = 0.543
    for idx in range(3, 18):
        t += 0.033
        snap, _ = pipeline.step(_make_camera_frame(idx, t), ctx)
        if snap.state is SystemState.ACTUATED:
            actuated_snap = snap
            break
    assert actuated_snap is not None
    assert actuated_snap.triggered_action is GestureType.INDEX_POINT
    assert pipeline.last_command.startswith("[DRY_RUN] chrome.exe | INDEX_POINT")
    assert sent_inputs == []  # dry_run=True never sends OS input

    # 3. Hand lost resets filter + classifier cleanly
    current_coords["detected"] = False
    snap, filtered = pipeline.step(_make_camera_frame(99, t + 0.033), ctx)
    assert filtered is None
    assert snap.state is SystemState.COOLDOWN


def test_run_atlas_stops_camera_monitor_and_extractor_on_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class FakeCamera:
        def __init__(self, camera_index: int = 0) -> None:
            self.camera_lost = False
            self.fault_reason = None

        def start(self) -> "FakeCamera":
            events.append("cam_start")
            return self

        def wait_for_next_frame(self, last_seen_id: int = -1, timeout_s: float = 0.1) -> bool:
            raise KeyboardInterrupt()

        def read_latest(self, last_seen_id: int = -1) -> None:
            return None

        def stop(self) -> None:
            events.append("cam_stop")

    class FakeMonitor:
        def __init__(self, poll_interval_s: float = 0.150) -> None:
            pass

        def start(self) -> None:
            events.append("mon_start")

        def get_context(self) -> OSContext:
            return OSContext(exe_name="default", window_title="", hwnd=0)

        def stop(self) -> None:
            events.append("mon_stop")

    class FakeExtractor:
        def process(self, frame: CameraFrame) -> HandLandmarks:
            raise AssertionError("Should not be called")

        def close(self) -> None:
            events.append("ext_close")

    from atlas_assist import main_atlas

    monkeypatch.setattr(main_atlas, "ThreadedCamera", FakeCamera)
    monkeypatch.setattr(main_atlas, "OSContextMonitor", FakeMonitor)
    monkeypatch.setattr(main_atlas, "LandmarkExtractor", FakeExtractor)

    rc = run_atlas(AtlasConfig(dry_run=True, headless=True, profiles_path=PROFILES_PATH))
    assert rc == 0
    assert events == ["cam_start", "mon_start", "cam_stop", "mon_stop", "ext_close"]


def test_run_atlas_renders_landmarks_and_overlay_and_exits_on_q(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    fist = _make_fist_coords()

    class FakeCamera:
        def __init__(self, camera_index: int = 0) -> None:
            self.camera_lost = False
            self.fault_reason = None

        def start(self) -> "FakeCamera":
            return self

        def wait_for_next_frame(self, last_seen_id: int = -1, timeout_s: float = 0.1) -> bool:
            return True

        def read_latest(self, last_seen_id: int = -1) -> CameraFrame:
            return _make_camera_frame(1, 0.01)

        def stop(self) -> None:
            events.append("cam_stop")

    class FakeMonitor:
        def __init__(self, poll_interval_s: float = 0.150) -> None:
            pass

        def start(self) -> None:
            pass

        def get_context(self) -> OSContext:
            return OSContext(exe_name="chrome.exe", window_title="Browser", hwnd=1)

        def stop(self) -> None:
            events.append("mon_stop")

    class FakeExtractor:
        def process(self, frame: CameraFrame) -> HandLandmarks:
            return HandLandmarks(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                detected=True,
                handedness="Right",
                confidence=0.95,
                coords_norm=fist,
            )

        def close(self) -> None:
            events.append("ext_close")

    from atlas_assist import main_atlas

    shown_shapes: list[tuple[int, ...]] = []
    monkeypatch.setattr(main_atlas, "ThreadedCamera", FakeCamera)
    monkeypatch.setattr(main_atlas, "OSContextMonitor", FakeMonitor)
    monkeypatch.setattr(main_atlas, "LandmarkExtractor", FakeExtractor)
    monkeypatch.setattr(main_atlas.cv2, "imshow", lambda _w, img: shown_shapes.append(img.shape))
    monkeypatch.setattr(main_atlas.cv2, "waitKey", lambda _ms: ord("q"))
    monkeypatch.setattr(main_atlas.cv2, "destroyAllWindows", lambda: events.append("destroy"))

    rc = run_atlas(AtlasConfig(dry_run=True, headless=False, profiles_path=PROFILES_PATH))
    assert rc == 0
    assert shown_shapes == [(240, 320, 3)]
    assert events == ["cam_stop", "mon_stop", "ext_close", "destroy"]

    shown_shapes.clear()
    events.clear()
    rc_mini = run_atlas(
        AtlasConfig(dry_run=True, headless=False, mini_hud=True, profiles_path=PROFILES_PATH)
    )
    assert rc_mini == 0
    assert shown_shapes == [(88, 320, 3)]
    assert events == ["cam_stop", "mon_stop", "ext_close", "destroy"]
