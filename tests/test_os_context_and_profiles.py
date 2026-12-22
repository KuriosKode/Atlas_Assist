"""Unit tests for Subsystem 3: OSContextMonitor and default_profiles.json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_assist.contracts import GestureType, OSContext
from atlas_assist.os_context import window_monitor
from atlas_assist.os_context.window_monitor import (
    DEFAULT_CONTEXT,
    OSContextMonitor,
    _resolve_exe_name,
    resolve_foreground_context,
)

PROFILES_PATH = (
    Path(__file__).resolve().parents[1]
    / "atlas_assist"
    / "profiles"
    / "default_profiles.json"
)


def test_os_context_monitor_daemon_thread_updates_context() -> None:
    calls = 0

    def fake_resolver() -> OSContext:
        nonlocal calls
        calls += 1
        return OSContext(exe_name="chrome.exe", window_title="Docs", hwnd=100 + calls)

    with OSContextMonitor(poll_interval_s=0.02, resolver=fake_resolver) as monitor:
        assert monitor.is_running
        deadline = time.monotonic() + 1.0
        while monitor.get_context().exe_name != "chrome.exe" and time.monotonic() < deadline:
            time.sleep(0.01)
        ctx = monitor.get_context()
        assert ctx.exe_name == "chrome.exe"
        assert ctx.window_title == "Docs"
        assert ctx.hwnd >= 101

    assert not monitor.is_running


def test_os_context_monitor_handles_resolver_exception_gracefully() -> None:
    def failing_resolver() -> OSContext:
        raise RuntimeError("boom")

    monitor = OSContextMonitor(resolver=failing_resolver)
    ctx = monitor.poll_once()
    assert ctx == DEFAULT_CONTEXT
    assert monitor.get_context() == DEFAULT_CONTEXT


def test_resolve_exe_name_uses_psutil_and_handles_access_denied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeAccessDenied(Exception):
        pass

    class FakeNoSuchProcess(Exception):
        pass

    class FakeProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def name(self) -> str:
            if self.pid == 10:
                return "Chrome.EXE"
            if self.pid == 20:
                raise FakeAccessDenied()
            raise FakeNoSuchProcess()

    fake_psutil = SimpleNamespace(
        Process=FakeProcess,
        AccessDenied=FakeAccessDenied,
        NoSuchProcess=FakeNoSuchProcess,
    )
    monkeypatch.setattr(window_monitor, "psutil", fake_psutil)

    assert _resolve_exe_name(10) == "chrome.exe"
    assert _resolve_exe_name(20) == "default"
    assert _resolve_exe_name(30) == "default"
    assert _resolve_exe_name(0) == "default"


def test_resolve_foreground_context_non_windows_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(window_monitor.sys, "platform", "linux")
    assert resolve_foreground_context() == DEFAULT_CONTEXT


def test_default_profiles_json_contains_all_apps_and_five_gestures() -> None:
    data = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    expected_apps = {"chrome.exe", "powerpnt.exe", "vlc.exe", "default"}
    assert expected_apps.issubset(data.keys())

    five_gestures = {
        GestureType.CLOSED_FIST.name,
        GestureType.OPEN_PALM.name,
        GestureType.INDEX_POINT.name,
        GestureType.THUMB_INDEX_PINCH.name,
        GestureType.VICTORY_V.name,
    }
    for app in expected_apps:
        assert five_gestures.issubset(data[app].keys())

    assert data["chrome.exe"]["INDEX_POINT"]["keys"] == ["PageDown"]
    assert data["chrome.exe"]["VICTORY_V"]["keys"] == ["PageUp"]
    assert data["chrome.exe"]["THUMB_INDEX_PINCH"]["type"] == "mouse_click"
    assert data["chrome.exe"]["OPEN_PALM"]["keys"] == ["Alt", "Left"]

    assert data["powerpnt.exe"]["INDEX_POINT"]["keys"] == ["Right"]
    assert data["powerpnt.exe"]["VICTORY_V"]["keys"] == ["Left"]
    assert data["powerpnt.exe"]["THUMB_INDEX_PINCH"]["keys"] == ["Space"]
    assert data["powerpnt.exe"]["OPEN_PALM"]["keys"] == ["B"]

    assert data["vlc.exe"]["OPEN_PALM"]["keys"] == ["Space"]
    assert data["vlc.exe"]["INDEX_POINT"]["keys"] == ["Ctrl", "Up"]
    assert data["vlc.exe"]["VICTORY_V"]["keys"] == ["Ctrl", "Down"]
    assert data["vlc.exe"]["THUMB_INDEX_PINCH"]["keys"] == ["Alt", "Right"]
