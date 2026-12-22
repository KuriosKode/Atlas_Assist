"""Subsystem 3: Asynchronous Win32 foreground OS context monitor.

Polls the active foreground window on a lightweight daemon thread every 150 ms
and publishes immutable OSContext snapshots behind a threading.Lock. Includes a
non-Windows mock fallback so unit tests run cleanly on any platform.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Callable, Optional

try:
    import psutil  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional runtime dependency
    psutil = None  # type: ignore[assignment]

from atlas_assist.contracts import OSContext

DEFAULT_CONTEXT = OSContext(exe_name="default", window_title="", hwnd=0)
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _resolve_process_name_win32(pid: int) -> str:
    """Resolve executable basename via Win32 APIs when psutil is unavailable."""
    if pid <= 0 or sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return "default"
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return "default"
    try:
        buf_size = ctypes.c_ulong(260)
        buf = ctypes.create_unicode_buffer(buf_size.value)
        ok = kernel32.QueryFullProcessImageNameW(
            handle, 0, buf, ctypes.byref(buf_size)
        )
        if not ok or not buf.value:
            return "default"
        return os.path.basename(buf.value).lower() or "default"
    except OSError:
        return "default"
    finally:
        kernel32.CloseHandle(handle)


def _resolve_exe_name(pid: int) -> str:
    """Resolve lowercased executable name for pid, returning 'default' on failure."""
    if pid <= 0:
        return "default"
    if psutil is not None:
        try:
            name = psutil.Process(pid).name()
            return name.lower() if name else "default"
        except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
            return "default"
    return _resolve_process_name_win32(pid)


def resolve_foreground_context() -> OSContext:
    """Query the current foreground OSContext (Win32 on Windows, fallback otherwise)."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return DEFAULT_CONTEXT

    user32 = ctypes.windll.user32
    hwnd = int(user32.GetForegroundWindow())
    if hwnd == 0:
        return DEFAULT_CONTEXT

    length = int(user32.GetWindowTextLengthW(hwnd))
    if length > 0:
        title_buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title_buf, length + 1)
        window_title = title_buf.value
    else:
        window_title = ""

    pid = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    exe_name = _resolve_exe_name(int(pid.value))

    return OSContext(exe_name=exe_name, window_title=window_title, hwnd=hwnd)


class OSContextMonitor:
    """Daemon-threaded foreground window monitor with lock-protected OSContext."""

    def __init__(
        self,
        poll_interval_s: float = 0.150,
        resolver: Optional[Callable[[], OSContext]] = None,
    ) -> None:
        if poll_interval_s <= 0.0:
            raise ValueError("poll_interval_s must be > 0")
        self.poll_interval_s = float(poll_interval_s)
        self._resolver: Callable[[], OSContext] = (
            resolver if resolver is not None else resolve_foreground_context
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._context: OSContext = DEFAULT_CONTEXT

    @property
    def is_running(self) -> bool:
        """Return True while the background polling thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the background daemon polling thread (idempotent)."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="OSContextMonitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        """Signal the polling thread to stop and wait up to timeout_s."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def get_context(self) -> OSContext:
        """Return the latest thread-safe OSContext snapshot."""
        with self._lock:
            return self._context

    def poll_once(self) -> OSContext:
        """Poll foreground context once and store it under the lock."""
        try:
            ctx = self._resolver()
        except Exception:
            ctx = DEFAULT_CONTEXT
        with self._lock:
            self._context = ctx
        return ctx

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.poll_once()
            self._stop_event.wait(self.poll_interval_s)

    def __enter__(self) -> "OSContextMonitor":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
