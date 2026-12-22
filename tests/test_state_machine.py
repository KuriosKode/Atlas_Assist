"""Unit tests for Subsystem 5: ReliabilityStateMachine (Midas Touch mitigation)."""

from __future__ import annotations

import random

import pytest

from atlas_assist.contracts import GesturePrediction, GestureType, SystemState
from atlas_assist.core.state_machine import ReliabilityStateMachine


def _pred(ts: float, gesture: GestureType, confidence: float = 0.95) -> GesturePrediction:
    return GesturePrediction(
        timestamp=ts,
        gesture=gesture,
        confidence=confidence,
        pointer_xy=(0.5, 0.5),
    )


def _arm_machine(sm: ReliabilityStateMachine, start_ts: float = 0.0) -> float:
    """Hold CLOSED_FIST for 500 ms to transition IDLE -> ARMED, then release."""
    t = start_ts
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.IDLE
    t += 0.500
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.ARMED
    assert snap.triggered_action is None
    # Release fist so disarming is not blocked by fist-release latch
    t += 0.033
    snap = sm.update(_pred(t, GestureType.NONE), hand_detected=True)
    assert snap.state is SystemState.ARMED
    return t


def test_brief_80ms_spasm_gestures_do_not_fire() -> None:
    sm = ReliabilityStateMachine()
    t = 1.0

    # 80 ms spasm in IDLE
    sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
    snap = sm.update(_pred(t + 0.080, GestureType.INDEX_POINT), hand_detected=True)
    assert snap.state is SystemState.IDLE
    assert snap.triggered_action is None

    # Arm machine, then test 80 ms spasm of INDEX_POINT while ARMED
    t = _arm_machine(sm, start_ts=2.0)
    t += 0.033
    snap1 = sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
    assert snap1.state is SystemState.ARMED
    assert snap1.triggered_action is None

    t += 0.080
    snap2 = sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
    assert snap2.state is SystemState.ARMED
    assert 0.49 <= snap2.persistence_progress <= 0.51
    assert snap2.triggered_action is None

    # Spasm ends
    t += 0.020
    snap3 = sm.update(_pred(t, GestureType.NONE), hand_detected=True)
    assert snap3.state is SystemState.ARMED
    assert snap3.persistence_progress == 0.0
    assert snap3.triggered_action is None


def test_500ms_engagement_then_170ms_index_point_fires_once_and_locks_cooldown() -> None:
    sm = ReliabilityStateMachine()
    t = 10.0

    # Hold CLOSED_FIST for 250 ms -> still IDLE, ~50% gate progress
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.IDLE
    assert snap.gate_progress == 0.0

    t += 0.250
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.IDLE
    assert snap.gate_progress == pytest.approx(0.5, abs=1e-6)

    # Reach 500 ms -> ARMED
    t += 0.250
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.ARMED
    assert snap.gate_progress == 1.0
    assert snap.triggered_action is None

    # Holding fist past 500 ms without releasing must NOT immediately disarm
    t += 0.600
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.ARMED

    # Release fist
    t += 0.033
    snap = sm.update(_pred(t, GestureType.NONE), hand_detected=True)
    assert snap.state is SystemState.ARMED

    # Hold INDEX_POINT for 170 ms (in steps) -> fires ONCE on entry to ACTUATED
    t += 0.033
    snap = sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
    assert snap.state is SystemState.ARMED
    assert snap.triggered_action is None

    t += 0.170
    snap = sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
    assert snap.state is SystemState.ACTUATED
    assert snap.persistence_progress == 1.0
    assert snap.triggered_action is GestureType.INDEX_POINT

    # Next frames during 500 ms cooldown must NOT re-trigger
    triggers_in_cooldown: list[GestureType] = []
    for _ in range(10):
        t += 0.040  # 400 ms total inside 500 ms cooldown
        snap = sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
        assert snap.state is SystemState.COOLDOWN
        if snap.triggered_action is not None:
            triggers_in_cooldown.append(snap.triggered_action)
    assert triggers_in_cooldown == []

    # Advance past 500 ms cooldown -> returns to ARMED with 0.0 persistence
    t += 0.150
    snap = sm.update(_pred(t, GestureType.INDEX_POINT), hand_detected=True)
    assert snap.state is SystemState.ARMED
    assert snap.persistence_progress == 0.0
    assert snap.triggered_action is None


def test_ten_minutes_random_incidental_gestures_while_idle_produce_zero_triggers() -> None:
    sm = ReliabilityStateMachine()
    rng = random.Random(42)
    non_fist_gestures = [
        GestureType.NONE,
        GestureType.OPEN_PALM,
        GestureType.INDEX_POINT,
        GestureType.THUMB_INDEX_PINCH,
        GestureType.VICTORY_V,
    ]

    t = 0.0
    dt = 1.0 / 30.0  # 30 FPS for 10 minutes (600 s = 18,000 frames)
    fist_streak_frames = 0
    trigger_count = 0

    for _ in range(18_000):
        t += dt
        hand_detected = rng.random() > 0.15
        if not hand_detected:
            gesture = GestureType.NONE
            fist_streak_frames = 0
        elif fist_streak_frames < 10 and rng.random() < 0.05:
            # Occasional brief (<333 ms) accidental fist that never reaches 500 ms
            gesture = GestureType.CLOSED_FIST
            fist_streak_frames += 1
        else:
            gesture = rng.choice(non_fist_gestures)
            fist_streak_frames = 0

        snap = sm.update(_pred(t, gesture), hand_detected=hand_detected)
        if snap.triggered_action is not None or snap.state is SystemState.ACTUATED:
            trigger_count += 1

    assert trigger_count == 0
    assert sm.state is SystemState.IDLE


def test_hand_lost_during_persistence_resets_timer() -> None:
    sm = ReliabilityStateMachine()
    t = _arm_machine(sm, start_ts=0.0)

    # Start holding VICTORY_V for 120 ms (75% of 160 ms)
    t += 0.033
    sm.update(_pred(t, GestureType.VICTORY_V), hand_detected=True)
    t += 0.120
    snap = sm.update(_pred(t, GestureType.VICTORY_V), hand_detected=True)
    assert snap.state is SystemState.ARMED
    assert snap.persistence_progress == pytest.approx(0.75, abs=1e-6)

    # Hand disappears for one frame -> immediate reset
    t += 0.033
    snap = sm.update(_pred(t, GestureType.VICTORY_V), hand_detected=False)
    assert snap.state is SystemState.ARMED
    assert snap.persistence_progress == 0.0
    assert snap.triggered_action is None

    # Reappear and hold only 100 ms -> must NOT trigger yet
    t += 0.033
    sm.update(_pred(t, GestureType.VICTORY_V), hand_detected=True)
    t += 0.100
    snap = sm.update(_pred(t, GestureType.VICTORY_V), hand_detected=True)
    assert snap.state is SystemState.ARMED
    assert snap.triggered_action is None

    # Finish remaining 60+ ms -> now triggers
    t += 0.065
    snap = sm.update(_pred(t, GestureType.VICTORY_V), hand_detected=True)
    assert snap.state is SystemState.ACTUATED
    assert snap.triggered_action is GestureType.VICTORY_V


def test_disarm_and_auto_idle_timeout() -> None:
    sm = ReliabilityStateMachine()
    t = _arm_machine(sm, start_ts=0.0)

    # Disarm by holding CLOSED_FIST for 500 ms
    t += 0.033
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.ARMED
    t += 0.500
    snap = sm.update(_pred(t, GestureType.CLOSED_FIST), hand_detected=True)
    assert snap.state is SystemState.IDLE
    assert snap.gate_progress == 0.0

    # Re-arm and test 8.0 s auto-idle timeout with no hand / NONE gesture
    t = _arm_machine(sm, start_ts=t + 0.100)
    t += 7.9
    snap = sm.update(_pred(t, GestureType.NONE), hand_detected=False)
    assert snap.state is SystemState.ARMED

    t += 0.2
    snap = sm.update(_pred(t, GestureType.NONE), hand_detected=False)
    assert snap.state is SystemState.IDLE
    assert snap.triggered_action is None


def test_fps_independence_of_monotonic_timing() -> None:
    sm_low_fps = ReliabilityStateMachine()
    sm_high_fps = ReliabilityStateMachine()

    # Both start fist at t=0.0 and hold until t=0.500
    sm_low_fps.update(_pred(0.0, GestureType.CLOSED_FIST), hand_detected=True)
    sm_high_fps.update(_pred(0.0, GestureType.CLOSED_FIST), hand_detected=True)

    # High FPS feeds 30 intermediate frames; low FPS feeds 1
    for i in range(1, 30):
        sm_high_fps.update(_pred(i * (0.500 / 30.0), GestureType.CLOSED_FIST), hand_detected=True)

    snap_low = sm_low_fps.update(_pred(0.500, GestureType.CLOSED_FIST), hand_detected=True)
    snap_high = sm_high_fps.update(_pred(0.500, GestureType.CLOSED_FIST), hand_detected=True)

    assert snap_low.state is SystemState.ARMED
    assert snap_high.state is SystemState.ARMED
