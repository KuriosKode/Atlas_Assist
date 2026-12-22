"""Subsystem 5: Deterministic reliability state machine for Midas Touch mitigation.

Enforces explicit engagement gating (500 ms CLOSED_FIST), temporal persistence
(160 ms continuous action gesture), edge-triggered actuation, post-trigger
cooldown lockout (500 ms), and automatic idle timeout (8.0 s) using monotonic
timestamps rather than frame counts.
"""

from __future__ import annotations

from typing import Optional

from atlas_assist.contracts import (
    GesturePrediction,
    GestureType,
    StateSnapshot,
    SystemState,
)


class ReliabilityStateMachine:
    """Deterministic, time-based state machine gating assistive OS actions."""

    def __init__(
        self,
        engagement_gate_ms: float = 500.0,
        temporal_persistence_ms: float = 160.0,
        cooldown_ms: float = 500.0,
        auto_idle_timeout_s: float = 8.0,
    ) -> None:
        if engagement_gate_ms <= 0.0:
            raise ValueError("engagement_gate_ms must be > 0")
        if temporal_persistence_ms <= 0.0:
            raise ValueError("temporal_persistence_ms must be > 0")
        if cooldown_ms < 0.0:
            raise ValueError("cooldown_ms must be >= 0")
        if auto_idle_timeout_s <= 0.0:
            raise ValueError("auto_idle_timeout_s must be > 0")

        self.engagement_gate_ms = float(engagement_gate_ms)
        self.temporal_persistence_ms = float(temporal_persistence_ms)
        self.cooldown_ms = float(cooldown_ms)
        self.auto_idle_timeout_s = float(auto_idle_timeout_s)

        self._state: SystemState = SystemState.IDLE
        self._gate_start_ts: Optional[float] = None
        self._persistence_start_ts: Optional[float] = None
        self._persistence_gesture: GestureType = GestureType.NONE
        self._cooldown_start_ts: Optional[float] = None
        self._last_activity_ts: Optional[float] = None
        self._require_fist_release: bool = False

    @property
    def state(self) -> SystemState:
        """Current state of the reliability state machine."""
        return self._state

    def reset(self) -> None:
        """Reset all timers and return to IDLE."""
        self._state = SystemState.IDLE
        self._gate_start_ts = None
        self._persistence_start_ts = None
        self._persistence_gesture = GestureType.NONE
        self._cooldown_start_ts = None
        self._last_activity_ts = None
        self._require_fist_release = False

    def _reset_persistence(self) -> None:
        self._persistence_start_ts = None
        self._persistence_gesture = GestureType.NONE

    def update(self, pred: GesturePrediction, hand_detected: bool) -> StateSnapshot:
        """Advance the state machine by one frame and return a StateSnapshot."""
        now = float(pred.timestamp)
        gesture = pred.gesture if hand_detected else GestureType.NONE

        if self._state is SystemState.IDLE:
            return self._handle_idle(now, gesture, hand_detected)

        if self._state is SystemState.ACTUATED:
            # ACTUATED is strictly a single-frame edge state; transition to COOLDOWN.
            self._state = SystemState.COOLDOWN
            if self._cooldown_start_ts is None:
                self._cooldown_start_ts = now
            return self._handle_cooldown(now, gesture, hand_detected)

        if self._state is SystemState.COOLDOWN:
            return self._handle_cooldown(now, gesture, hand_detected)

        return self._handle_armed(now, gesture, hand_detected)

    def _handle_idle(
        self, now: float, gesture: GestureType, hand_detected: bool
    ) -> StateSnapshot:
        self._reset_persistence()
        if hand_detected and gesture is GestureType.CLOSED_FIST:
            if self._gate_start_ts is None:
                self._gate_start_ts = now
            elapsed_ms = max(0.0, (now - self._gate_start_ts) * 1000.0)
            gate_progress = min(1.0, elapsed_ms / self.engagement_gate_ms)
            if elapsed_ms >= self.engagement_gate_ms:
                self._state = SystemState.ARMED
                self._gate_start_ts = None
                self._last_activity_ts = now
                self._require_fist_release = True
                return StateSnapshot(
                    state=SystemState.ARMED,
                    active_gesture=gesture,
                    gate_progress=1.0,
                    persistence_progress=0.0,
                    triggered_action=None,
                )
            return StateSnapshot(
                state=SystemState.IDLE,
                active_gesture=gesture,
                gate_progress=gate_progress,
                persistence_progress=0.0,
                triggered_action=None,
            )

        self._gate_start_ts = None
        return StateSnapshot(
            state=SystemState.IDLE,
            active_gesture=gesture,
            gate_progress=0.0,
            persistence_progress=0.0,
            triggered_action=None,
        )

    def _handle_armed(
        self, now: float, gesture: GestureType, hand_detected: bool
    ) -> StateSnapshot:
        if self._last_activity_ts is None:
            self._last_activity_ts = now

        if hand_detected and gesture is not GestureType.NONE:
            self._last_activity_ts = now
        elif (now - self._last_activity_ts) >= self.auto_idle_timeout_s:
            self.reset()
            return StateSnapshot(
                state=SystemState.IDLE,
                active_gesture=gesture,
                gate_progress=0.0,
                persistence_progress=0.0,
                triggered_action=None,
            )

        if not hand_detected:
            self._reset_persistence()
            self._gate_start_ts = None
            self._require_fist_release = False
            return StateSnapshot(
                state=SystemState.ARMED,
                active_gesture=GestureType.NONE,
                gate_progress=1.0,
                persistence_progress=0.0,
                triggered_action=None,
            )

        if gesture is not GestureType.CLOSED_FIST:
            self._require_fist_release = False

        if gesture is GestureType.CLOSED_FIST:
            self._reset_persistence()
            if self._require_fist_release:
                return StateSnapshot(
                    state=SystemState.ARMED,
                    active_gesture=gesture,
                    gate_progress=1.0,
                    persistence_progress=0.0,
                    triggered_action=None,
                )
            if self._gate_start_ts is None:
                self._gate_start_ts = now
            elapsed_ms = max(0.0, (now - self._gate_start_ts) * 1000.0)
            if elapsed_ms >= self.engagement_gate_ms:
                self.reset()
                return StateSnapshot(
                    state=SystemState.IDLE,
                    active_gesture=gesture,
                    gate_progress=0.0,
                    persistence_progress=0.0,
                    triggered_action=None,
                )
            gate_progress = max(0.0, 1.0 - (elapsed_ms / self.engagement_gate_ms))
            return StateSnapshot(
                state=SystemState.ARMED,
                active_gesture=gesture,
                gate_progress=gate_progress,
                persistence_progress=0.0,
                triggered_action=None,
            )

        self._gate_start_ts = None

        if gesture is GestureType.NONE:
            self._reset_persistence()
            return StateSnapshot(
                state=SystemState.ARMED,
                active_gesture=GestureType.NONE,
                gate_progress=1.0,
                persistence_progress=0.0,
                triggered_action=None,
            )

        # Action gesture persistence buildup
        if self._persistence_gesture is not gesture or self._persistence_start_ts is None:
            self._persistence_gesture = gesture
            self._persistence_start_ts = now

        elapsed_ms = max(0.0, (now - self._persistence_start_ts) * 1000.0)
        persistence_progress = min(1.0, elapsed_ms / self.temporal_persistence_ms)

        if elapsed_ms >= self.temporal_persistence_ms:
            self._state = SystemState.ACTUATED
            self._cooldown_start_ts = now
            self._reset_persistence()
            return StateSnapshot(
                state=SystemState.ACTUATED,
                active_gesture=gesture,
                gate_progress=1.0,
                persistence_progress=1.0,
                triggered_action=gesture,
            )

        return StateSnapshot(
            state=SystemState.ARMED,
            active_gesture=gesture,
            gate_progress=1.0,
            persistence_progress=persistence_progress,
            triggered_action=None,
        )

    def _handle_cooldown(
        self, now: float, gesture: GestureType, hand_detected: bool
    ) -> StateSnapshot:
        if hand_detected and gesture is not GestureType.NONE:
            self._last_activity_ts = now

        cooldown_start = self._cooldown_start_ts if self._cooldown_start_ts is not None else now
        elapsed_ms = max(0.0, (now - cooldown_start) * 1000.0)

        if elapsed_ms >= self.cooldown_ms:
            self._state = SystemState.ARMED
            self._cooldown_start_ts = None
            self._gate_start_ts = None
            self._reset_persistence()
            self._require_fist_release = hand_detected and gesture is GestureType.CLOSED_FIST
            return StateSnapshot(
                state=SystemState.ARMED,
                active_gesture=gesture,
                gate_progress=1.0,
                persistence_progress=0.0,
                triggered_action=None,
            )

        return StateSnapshot(
            state=SystemState.COOLDOWN,
            active_gesture=gesture,
            gate_progress=1.0,
            persistence_progress=0.0,
            triggered_action=None,
        )
