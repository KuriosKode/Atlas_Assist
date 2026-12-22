from dataclasses import FrozenInstanceError

import pytest

from atlas_assist.contracts import GestureType, OSContext, StateSnapshot, SystemState


def test_system_state_contains_phase4_states() -> None:
    assert {state.name for state in SystemState} == {
        "IDLE",
        "ARMED",
        "ACTUATED",
        "COOLDOWN",
    }


def test_state_snapshot_carries_state_progress_and_edge_action() -> None:
    snapshot = StateSnapshot(
        state=SystemState.ACTUATED,
        active_gesture=GestureType.INDEX_POINT,
        gate_progress=1.0,
        persistence_progress=1.0,
        triggered_action=GestureType.INDEX_POINT,
    )

    assert snapshot.state is SystemState.ACTUATED
    assert snapshot.active_gesture is GestureType.INDEX_POINT
    assert snapshot.gate_progress == 1.0
    assert snapshot.persistence_progress == 1.0
    assert snapshot.triggered_action is GestureType.INDEX_POINT
    with pytest.raises(FrozenInstanceError):
        snapshot.state = SystemState.COOLDOWN  # type: ignore[misc]


def test_state_snapshot_allows_no_action_on_non_trigger_frame() -> None:
    snapshot = StateSnapshot(
        state=SystemState.ARMED,
        active_gesture=GestureType.NONE,
        gate_progress=1.0,
        persistence_progress=0.0,
        triggered_action=None,
    )

    assert snapshot.triggered_action is None


def test_os_context_carries_foreground_identity() -> None:
    context = OSContext(exe_name="chrome.exe", window_title="Example", hwnd=42)

    assert context.exe_name == "chrome.exe"
    assert context.window_title == "Example"
    assert context.hwnd == 42
