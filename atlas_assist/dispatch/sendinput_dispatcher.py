"""Subsystem 4: Native Win32 SendInput hardware action dispatcher.

Provides exact 64-bit compatible winuser.h ctypes structures (INPUT, MOUSEINPUT,
KEYBDINPUT, HARDWAREINPUT), low-level scan-code keyboard and absolute mouse
synthesis, and profile-driven ActionDispatcher with dry-run support.
"""

from __future__ import annotations

import ctypes
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

from atlas_assist.contracts import GestureType, OSContext

logger = logging.getLogger(__name__)

# Win32 SendInput constants (winuser.h)
INPUT_MOUSE: int = 0
INPUT_KEYBOARD: int = 1
INPUT_HARDWARE: int = 2

KEYEVENTF_EXTENDEDKEY: int = 0x0001
KEYEVENTF_KEYUP: int = 0x0002
KEYEVENTF_UNICODE: int = 0x0004
KEYEVENTF_SCANCODE: int = 0x0008

MOUSEEVENTF_MOVE: int = 0x0001
MOUSEEVENTF_LEFTDOWN: int = 0x0002
MOUSEEVENTF_LEFTUP: int = 0x0004
MOUSEEVENTF_ABSOLUTE: int = 0x8000

ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class MOUSEINPUT(ctypes.Structure):
    """Win32 MOUSEINPUT structure matching winuser.h."""

    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    """Win32 KEYBDINPUT structure matching winuser.h."""

    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    """Win32 HARDWAREINPUT structure matching winuser.h."""

    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class INPUT_UNION(ctypes.Union):
    """Win32 INPUT anonymous union matching winuser.h."""

    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    """Win32 INPUT structure matching winuser.h (40 bytes on x64, 28 on x86)."""

    _anonymous_ = ("union",)
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("union", INPUT_UNION),
    ]


# Hardware Set 1 make scan codes: key_name_lower -> (scancode, is_extended)
SCAN_CODES: dict[str, tuple[int, bool]] = {
    "ctrl": (0x1D, False),
    "alt": (0x38, False),
    "shift": (0x2A, False),
    "space": (0x39, False),
    "enter": (0x1C, False),
    "escape": (0x01, False),
    "b": (0x30, False),
    "up": (0x48, True),
    "down": (0x50, True),
    "left": (0x4B, True),
    "right": (0x4D, True),
    "pageup": (0x49, True),
    "pagedown": (0x51, True),
    "mediaplaypause": (0x22, True),
}


def _get_win32_send_input() -> Optional[Any]:
    """Return user32.SendInput bound with use_last_error=True and x64 argtypes."""
    if sys.platform != "win32" or not hasattr(ctypes, "WinDLL"):
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    send_input = user32.SendInput
    send_input.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
    send_input.restype = ctypes.c_uint
    return send_input


def _default_send_inputs(*inputs: INPUT) -> int:
    """Dispatch INPUT structures through user32.SendInput on Windows."""
    if not inputs:
        return 0
    send_input = _get_win32_send_input()
    if send_input is None:
        return len(inputs)
    arr = (INPUT * len(inputs))(*inputs)
    ctypes.set_last_error(0)
    sent = int(send_input(len(inputs), arr, ctypes.sizeof(INPUT)))
    if sent != len(inputs):
        err = ctypes.get_last_error()
        logger.error(
            "SendInput failed: sent %d of %d inputs (last_error=%d)",
            sent,
            len(inputs),
            err,
        )
    return sent


class SendInputSynthesizer:
    """Low-level Win32 SendInput hardware keyboard and mouse synthesizer."""

    def __init__(
        self,
        send_fn: Optional[Callable[..., int]] = None,
        hold_duration_s: float = 0.015,
    ) -> None:
        self._send_fn: Callable[..., int] = (
            send_fn if send_fn is not None else _default_send_inputs
        )
        self.hold_duration_s = float(hold_duration_s)

    @staticmethod
    def _make_key_input(scancode: int, flags: int) -> INPUT:
        return INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(
                wVk=0,
                wScan=scancode,
                dwFlags=flags,
                time=0,
                dwExtraInfo=0,
            ),
        )

    def press_key_scancode(self, scancode: int, extended: bool = False) -> None:
        """Press and release a hardware scan code with a 15 ms hold."""
        base_flags = KEYEVENTF_SCANCODE | (KEYEVENTF_EXTENDEDKEY if extended else 0)
        self._send_fn(self._make_key_input(scancode, base_flags))
        if self.hold_duration_s > 0.0:
            time.sleep(self.hold_duration_s)
        self._send_fn(self._make_key_input(scancode, base_flags | KEYEVENTF_KEYUP))

    def press_hotkey(
        self,
        modifier_scancode: int,
        key_scancode: int,
        modifier_extended: bool = False,
        key_extended: bool = False,
    ) -> None:
        """Press a modifier + key chord using hardware scan codes."""
        mod_flags = KEYEVENTF_SCANCODE | (
            KEYEVENTF_EXTENDEDKEY if modifier_extended else 0
        )
        key_flags = KEYEVENTF_SCANCODE | (KEYEVENTF_EXTENDEDKEY if key_extended else 0)

        self._send_fn(self._make_key_input(modifier_scancode, mod_flags))
        self._send_fn(self._make_key_input(key_scancode, key_flags))
        if self.hold_duration_s > 0.0:
            time.sleep(self.hold_duration_s)
        self._send_fn(
            self._make_key_input(key_scancode, key_flags | KEYEVENTF_KEYUP)
        )
        self._send_fn(
            self._make_key_input(modifier_scancode, mod_flags | KEYEVENTF_KEYUP)
        )

    def mouse_click_left(self) -> None:
        """Synthesize a left mouse button down + 15 ms hold + up click."""
        down = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTDOWN,
                time=0,
                dwExtraInfo=0,
            ),
        )
        up = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTUP,
                time=0,
                dwExtraInfo=0,
            ),
        )
        self._send_fn(down)
        if self.hold_duration_s > 0.0:
            time.sleep(self.hold_duration_s)
        self._send_fn(up)

    def move_cursor_normalized(
        self, x_norm: float, y_norm: float, margin: float = 0.15
    ) -> tuple[int, int]:
        """Map inner webcam box [margin, 1 - margin] to desktop [0, 65535]."""
        if not (0.0 <= margin < 0.5):
            raise ValueError("margin must be in [0.0, 0.5)")
        span = 1.0 - 2.0 * margin
        u = min(1.0, max(0.0, (x_norm - margin) / span))
        v = min(1.0, max(0.0, (y_norm - margin) / span))
        dx = int(round(u * 65535.0))
        dy = int(round(v * 65535.0))

        move = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=dx,
                dy=dy,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                time=0,
                dwExtraInfo=0,
            ),
        )
        self._send_fn(move)
        return (dx, dy)


class ActionDispatcher:
    """Profile-driven dispatcher mapping GestureType + OSContext to SendInput."""

    def __init__(
        self,
        profiles_path: Union[str, Path],
        synthesizer: Optional[SendInputSynthesizer] = None,
    ) -> None:
        self.profiles_path = Path(profiles_path)
        with self.profiles_path.open("r", encoding="utf-8") as fh:
            raw: dict[str, dict[str, dict[str, Any]]] = json.load(fh)
        self._profiles: dict[str, dict[str, dict[str, Any]]] = {
            k.lower(): v for k, v in raw.items()
        }
        self._synth = synthesizer if synthesizer is not None else SendInputSynthesizer()

    def _lookup_binding(
        self, gesture: GestureType, context: OSContext
    ) -> tuple[str, Optional[dict[str, Any]]]:
        exe_key = context.exe_name.lower() if context.exe_name else "default"
        if exe_key not in self._profiles:
            exe_key = "default"
        profile = self._profiles.get(exe_key, {})
        return exe_key, profile.get(gesture.name)

    def dispatch(
        self, gesture: GestureType, context: OSContext, dry_run: bool = False
    ) -> str:
        """Resolve active app profile for gesture and execute or log in dry_run."""
        exe_key, binding = self._lookup_binding(gesture, context)
        if not binding or binding.get("type", "none") == "none":
            msg = f"NOOP: {exe_key} | {gesture.name}"
            logger.debug(msg)
            return msg

        action_type = binding["type"]
        desc = binding.get("description", action_type)
        prefix = "[DRY_RUN]" if dry_run else "[DISPATCHED]"
        summary = f"{prefix} {exe_key} | {gesture.name} -> {desc}"

        if dry_run:
            logger.info(summary)
            return summary

        if action_type == "key_press":
            keys = binding["keys"]
            scancode, extended = SCAN_CODES[keys[0].lower()]
            self._synth.press_key_scancode(scancode, extended=extended)
        elif action_type == "key_combo":
            keys = binding["keys"]
            mod_sc, mod_ext = SCAN_CODES[keys[0].lower()]
            key_sc, key_ext = SCAN_CODES[keys[1].lower()]
            self._synth.press_hotkey(
                mod_sc,
                key_sc,
                modifier_extended=mod_ext,
                key_extended=key_ext,
            )
        elif action_type == "mouse_click":
            self._synth.mouse_click_left()
        else:
            raise ValueError(f"Unsupported action type: {action_type!r}")

        logger.info(summary)
        return summary
