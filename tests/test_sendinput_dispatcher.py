"""Unit tests for Subsystem 4: Win32 SendInput structs and ActionDispatcher."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from atlas_assist.contracts import GestureType, OSContext
from atlas_assist.dispatch.sendinput_dispatcher import (
    HARDWAREINPUT,
    INPUT,
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    INPUT_UNION,
    KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_SCANCODE,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEINPUT,
    SCAN_CODES,
    ActionDispatcher,
    SendInputSynthesizer,
)

PROFILES_PATH = (
    Path(__file__).resolve().parents[1]
    / "atlas_assist"
    / "profiles"
    / "default_profiles.json"
)


def test_winuser_ctypes_struct_sizes_match_architecture() -> None:
    is_64bit = ctypes.sizeof(ctypes.c_void_p) == 8
    if is_64bit:
        assert ctypes.sizeof(MOUSEINPUT) == 32
        assert ctypes.sizeof(KEYBDINPUT) == 24
        assert ctypes.sizeof(HARDWAREINPUT) == 8
        assert ctypes.sizeof(INPUT_UNION) == 32
        assert ctypes.sizeof(INPUT) == 40
    else:
        assert ctypes.sizeof(INPUT) == 28


def test_press_key_scancode_sends_down_and_up_with_extended_flag() -> None:
    recorded: list[INPUT] = []
    synth = SendInputSynthesizer(
        send_fn=lambda *ins: recorded.extend(ins) or len(ins),
        hold_duration_s=0.0,
    )

    sc, ext = SCAN_CODES["pagedown"]
    synth.press_key_scancode(sc, extended=ext)

    assert len(recorded) == 2
    assert recorded[0].type == INPUT_KEYBOARD
    assert recorded[0].ki.wScan == 0x51
    assert recorded[0].ki.dwFlags == (KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY)
    assert recorded[1].ki.dwFlags == (
        KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
    )


def test_press_hotkey_sends_modifier_and_key_in_order() -> None:
    recorded: list[INPUT] = []
    synth = SendInputSynthesizer(
        send_fn=lambda *ins: recorded.extend(ins) or len(ins),
        hold_duration_s=0.0,
    )

    alt_sc, alt_ext = SCAN_CODES["alt"]
    left_sc, left_ext = SCAN_CODES["left"]
    synth.press_hotkey(alt_sc, left_sc, modifier_extended=alt_ext, key_extended=left_ext)

    assert len(recorded) == 4
    assert [(i.ki.wScan, i.ki.dwFlags & KEYEVENTF_KEYUP) for i in recorded] == [
        (0x38, 0),
        (0x4B, 0),
        (0x4B, KEYEVENTF_KEYUP),
        (0x38, KEYEVENTF_KEYUP),
    ]


def test_mouse_click_left_and_move_cursor_normalized_padded_box() -> None:
    recorded: list[INPUT] = []
    synth = SendInputSynthesizer(
        send_fn=lambda *ins: recorded.extend(ins) or len(ins),
        hold_duration_s=0.0,
    )

    assert synth.move_cursor_normalized(0.15, 0.15) == (0, 0)
    assert synth.move_cursor_normalized(0.0, 0.0) == (0, 0)
    assert synth.move_cursor_normalized(0.50, 0.50) == (32768, 32768)
    assert synth.move_cursor_normalized(0.85, 0.85) == (65535, 65535)
    assert synth.move_cursor_normalized(1.0, 1.0) == (65535, 65535)

    assert recorded[2].type == INPUT_MOUSE
    assert recorded[2].mi.dwFlags == (MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)

    recorded.clear()
    synth.mouse_click_left()
    assert len(recorded) == 2
    assert recorded[0].mi.dwFlags == MOUSEEVENTF_LEFTDOWN
    assert recorded[1].mi.dwFlags == MOUSEEVENTF_LEFTUP


def test_action_dispatcher_dry_run_and_app_profile_routing() -> None:
    recorded: list[INPUT] = []
    synth = SendInputSynthesizer(
        send_fn=lambda *ins: recorded.extend(ins) or len(ins),
        hold_duration_s=0.0,
    )
    dispatcher = ActionDispatcher(PROFILES_PATH, synthesizer=synth)

    chrome_ctx = OSContext(exe_name="chrome.exe", window_title="Tab", hwnd=1)
    dry_msg = dispatcher.dispatch(GestureType.OPEN_PALM, chrome_ctx, dry_run=True)
    assert dry_msg.startswith("[DRY_RUN] chrome.exe | OPEN_PALM")
    assert recorded == []

    live_msg = dispatcher.dispatch(GestureType.OPEN_PALM, chrome_ctx, dry_run=False)
    assert live_msg.startswith("[DISPATCHED] chrome.exe | OPEN_PALM")
    assert len(recorded) == 4  # Alt + Left down/up

    recorded.clear()
    unknown_ctx = OSContext(exe_name="notepad.exe", window_title="Untitled", hwnd=2)
    fallback_msg = dispatcher.dispatch(
        GestureType.THUMB_INDEX_PINCH, unknown_ctx, dry_run=False
    )
    assert fallback_msg.startswith("[DISPATCHED] default | THUMB_INDEX_PINCH")
    assert len(recorded) == 2  # mouse left down/up

    recorded.clear()
    noop_msg = dispatcher.dispatch(GestureType.CLOSED_FIST, chrome_ctx, dry_run=False)
    assert noop_msg.startswith("NOOP:")
    assert recorded == []


def test_default_send_inputs_logs_last_error_when_sendinput_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from atlas_assist.dispatch import sendinput_dispatcher

    def fake_send_input(count: int, arr: object, size: int) -> int:
        assert size == ctypes.sizeof(INPUT)
        ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED (e.g., UIPI block)
        return 0

    monkeypatch.setattr(
        sendinput_dispatcher, "_get_win32_send_input", lambda: fake_send_input
    )

    sample = INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=0, wScan=0x39, dwFlags=KEYEVENTF_SCANCODE, time=0, dwExtraInfo=0),
    )
    with caplog.at_level("ERROR"):
        sent = sendinput_dispatcher._default_send_inputs(sample)

    assert sent == 0
    assert "SendInput failed: sent 0 of 1 inputs (last_error=5)" in caplog.text
