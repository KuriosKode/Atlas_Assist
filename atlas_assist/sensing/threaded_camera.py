"""Week 3 (Subsystem 1A): Decoupled multithreaded `ThreadedCamera`.

Implements a single-producer latest-frame mailbox owning `cv2.VideoCapture`
exclusively on a background daemon worker thread:
- Bounded storage of size 1 (`_latest_frame`); stale unread frames are overwritten
  by reference replacement (never in-place buffer mutation) and counted in
  `dropped_frames` (R05, R06).
- Published `CameraFrame.bgr` and `CameraFrame.rgb` tensors have `writeable=False`
  enforced at the NumPy buffer level so neither producer nor consumer can mutate
  a published frame snapshot (R05, SEN-T09).
- Acquisition completion is timestamped via `time.monotonic()` (R07).
- Mid-stream camera disconnect or invalid frames trigger bounded non-busy-wait
  retries via `_stop_event.wait(...)` and fail closed (`CAMERA_LOST`) once
  `max_consecutive_failures` is reached, suppressing stale frames (R08, R12, SEN-T06).
- `stop()` signals termination, joins with a bounded deadline, and guarantees the
  worker thread exclusively releases the native capture handle (SAD.md, OD12, SEN-T07).
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from atlas_assist.contracts import CameraFrame
from atlas_assist.sensing.frame_inspector import (
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    validate_bgr_frame,
)

DEFAULT_TARGET_FPS: float = 30.0
DEFAULT_BUFFER_SIZE: int = 1
DEFAULT_MAX_CONSECUTIVE_FAILURES: int = 10
DEFAULT_RETRY_DELAY_S: float = 0.05
DEFAULT_STOP_TIMEOUT_S: float = 2.0


@dataclass(frozen=True)
class CameraDiagnostics:
    """Actual hardware/driver negotiation metadata reported by OpenCV."""

    backend_name: str
    requested_resolution: tuple[int, int]
    actual_resolution: tuple[int, int]
    requested_fps: float
    reported_fps: float
    prefer_mjpg: bool
    reported_fourcc: str
    buffer_size_set_accepted: bool
    reported_buffer_size: float


def _decode_fourcc(fourcc_val: float) -> str:
    """Decode numeric `CAP_PROP_FOURCC` into a printable 4-character string."""
    try:
        code = int(fourcc_val) & 0xFFFFFFFF
    except (TypeError, ValueError, OverflowError):
        return "UNKNOWN"
    if code == 0:
        return "DEFAULT"
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    if all(32 <= ord(ch) <= 126 for ch in chars):
        return "".join(chars)
    return f"0x{code:08X}"


def _safe_cap_get(cap: Any, prop_id: int, default: float = 0.0) -> float:
    getter = getattr(cap, "get", None)
    if getter is None:
        return default
    try:
        val = float(getter(prop_id))
        return val
    except Exception:
        return default


def configure_and_open_capture(
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    target_fps: float = DEFAULT_TARGET_FPS,
    buffer_size: int = DEFAULT_BUFFER_SIZE,
    prefer_mjpg: bool = True,
    backend_preference: str = "auto",
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    platform: Optional[str] = None,
) -> tuple[Any, CameraDiagnostics]:
    """Open and configure `VideoCapture` with bounded buffer and 30 FPS negotiation.

    Args:
        camera_index: Non-negative webcam index.
        width: Nominal capture width in pixels.
        height: Nominal capture height in pixels.
        target_fps: Requested hardware capture rate in Hz.
        buffer_size: Advisory driver queue size (`CAP_PROP_BUFFERSIZE = 1`).
        prefer_mjpg: Request `MJPG` fourcc to unlock 30 FPS on UVC webcams that
            otherwise default to 10 FPS uncompressed modes under DirectShow.
        backend_preference: `"auto"` (`CAP_DSHOW` then default on Windows),
            `"dshow"`, `"msmf"`, or `"default"`.
        capture_factory: Injectable `cv2.VideoCapture` constructor.
        platform: Optional platform override for deterministic cross-platform tests.

    Returns:
        Tuple `(capture_handle, CameraDiagnostics)`.

    Raises:
        ValueError: On invalid configuration arguments.
        RuntimeError: With `CAMERA_LOST` prefix if all candidate backends fail.
    """
    if camera_index < 0:
        raise ValueError(f"camera_index must be >= 0, got {camera_index}.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Resolution must be positive, got {width}x{height}.")
    if target_fps <= 0.0:
        raise ValueError(f"target_fps must be > 0, got {target_fps}.")
    if buffer_size <= 0:
        raise ValueError(f"buffer_size must be > 0, got {buffer_size}.")

    pref = backend_preference.lower().strip()
    active_platform = sys.platform if platform is None else platform

    candidates: list[tuple[Optional[int], str]]
    if pref == "auto":
        if active_platform == "win32":
            # Windows 11 empirical verification (HW-OBS-001 / OD12): OpenCV default
            # backend (CAP_MSMF) negotiates 30 FPS with CAP_PROP_BUFFERSIZE=1, whereas
            # legacy CAP_DSHOW throttled YUY2 to 10 FPS with reported_buf=-1.0.
            # Fall back automatically to CAP_DSHOW if default backend fails to open.
            candidates = [(None, "DEFAULT"), (cv2.CAP_DSHOW, "CAP_DSHOW")]
        else:
            candidates = [(None, "DEFAULT")]
    elif pref == "dshow":
        candidates = [(cv2.CAP_DSHOW, "CAP_DSHOW")]
    elif pref == "msmf":
        msmf_flag = getattr(cv2, "CAP_MSMF", None)
        candidates = [(msmf_flag, "CAP_MSMF")] if msmf_flag is not None else [(None, "DEFAULT")]
    elif pref == "default":
        candidates = [(None, "DEFAULT")]
    else:
        raise ValueError(
            f"Unsupported backend_preference={backend_preference!r}; "
            "expected 'auto', 'dshow', 'msmf', or 'default'."
        )

    for backend_flag, backend_name in candidates:
        cap: Optional[Any] = None
        try:
            cap = (
                capture_factory(camera_index)
                if backend_flag is None
                else capture_factory(camera_index, backend_flag)
            )
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue

            resolved_name = backend_name
            if backend_flag is None:
                get_name = getattr(cap, "getBackendName", None)
                if callable(get_name):
                    try:
                        raw_name = str(get_name()).strip()
                        if raw_name:
                            resolved_name = f"DEFAULT ({raw_name})"
                    except Exception:
                        pass

            buf_ok = bool(cap.set(cv2.CAP_PROP_BUFFERSIZE, float(buffer_size)))
            if prefer_mjpg:
                mjpg_code = float(cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FOURCC, mjpg_code)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            cap.set(cv2.CAP_PROP_FPS, float(target_fps))

            actual_w = int(_safe_cap_get(cap, cv2.CAP_PROP_FRAME_WIDTH, float(width)))
            actual_h = int(_safe_cap_get(cap, cv2.CAP_PROP_FRAME_HEIGHT, float(height)))
            rep_fps = _safe_cap_get(cap, cv2.CAP_PROP_FPS, 0.0)
            rep_fourcc = _decode_fourcc(_safe_cap_get(cap, cv2.CAP_PROP_FOURCC, 0.0))
            rep_buf = _safe_cap_get(cap, cv2.CAP_PROP_BUFFERSIZE, float(buffer_size))

            diag = CameraDiagnostics(
                backend_name=resolved_name,
                requested_resolution=(width, height),
                actual_resolution=(
                    actual_w if actual_w > 0 else width,
                    actual_h if actual_h > 0 else height,
                ),
                requested_fps=float(target_fps),
                reported_fps=rep_fps,
                prefer_mjpg=prefer_mjpg,
                reported_fourcc=rep_fourcc,
                buffer_size_set_accepted=buf_ok,
                reported_buffer_size=rep_buf,
            )
            return cap, diag
        except Exception:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    raise RuntimeError(
        f"CAMERA_LOST: Failed to open webcam index {camera_index} "
        f"(backend_preference={backend_preference!r})."
    )


class ThreadedCamera:
    """Asynchronous single-slot latest-frame webcam producer (Subsystem 1A)."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = DEFAULT_FRAME_WIDTH,
        height: int = DEFAULT_FRAME_HEIGHT,
        flip_horizontal: bool = True,
        target_fps: float = DEFAULT_TARGET_FPS,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        prefer_mjpg: bool = True,
        backend_preference: str = "auto",
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
        retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
        stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
        capture_factory: Callable[..., Any] = cv2.VideoCapture,
        monotonic_fn: Callable[[], float] = time.monotonic,
        platform: Optional[str] = None,
    ) -> None:
        if max_consecutive_failures <= 0:
            raise ValueError(
                f"max_consecutive_failures must be > 0, got {max_consecutive_failures}."
            )
        if retry_delay_s < 0.0:
            raise ValueError(f"retry_delay_s must be >= 0.0, got {retry_delay_s}.")
        if stop_timeout_s <= 0.0:
            raise ValueError(f"stop_timeout_s must be > 0.0, got {stop_timeout_s}.")

        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._flip_horizontal = bool(flip_horizontal)
        self._target_fps = float(target_fps)
        self._buffer_size = int(buffer_size)
        self._prefer_mjpg = bool(prefer_mjpg)
        self._backend_preference = backend_preference
        self._max_consecutive_failures = int(max_consecutive_failures)
        self._retry_delay_s = float(retry_delay_s)
        self._stop_timeout_s = float(stop_timeout_s)
        self._capture_factory = capture_factory
        self._monotonic_fn = monotonic_fn
        self._platform = platform

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[CameraFrame] = None
        self._latest_consumed: bool = True
        self._next_frame_id: int = 0
        self._frames_captured: int = 0
        self._dropped_frames: int = 0
        self._invalid_frames: int = 0
        self._consecutive_failures: int = 0
        self._camera_lost: bool = False
        self._fault_reason: Optional[str] = None
        self._diagnostics: Optional[CameraDiagnostics] = None
        self._started: bool = False

    @property
    def diagnostics(self) -> Optional[CameraDiagnostics]:
        with self._lock:
            return self._diagnostics

    @property
    def frames_captured(self) -> int:
        with self._lock:
            return self._frames_captured

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped_frames

    @property
    def invalid_frames(self) -> int:
        with self._lock:
            return self._invalid_frames

    @property
    def camera_lost(self) -> bool:
        with self._lock:
            return self._camera_lost

    @property
    def fault_reason(self) -> Optional[str]:
        with self._lock:
            return self._fault_reason

    @property
    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def start(self) -> "ThreadedCamera":
        """Open camera and launch background producer daemon thread.

        Transfers exclusive ownership of the opened `VideoCapture` handle to the
        worker thread, which guarantees `cap.release()` on exit.
        """
        if self._started and self.is_running:
            return self
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("ThreadedCamera worker thread is still active.")

        cap, diag = configure_and_open_capture(
            camera_index=self._camera_index,
            width=self._width,
            height=self._height,
            target_fps=self._target_fps,
            buffer_size=self._buffer_size,
            prefer_mjpg=self._prefer_mjpg,
            backend_preference=self._backend_preference,
            capture_factory=self._capture_factory,
            platform=self._platform,
        )

        with self._lock:
            self._diagnostics = diag
            self._latest_frame = None
            self._latest_consumed = True
            self._camera_lost = False
            self._fault_reason = None
            self._consecutive_failures = 0

        self._stop_event.clear()
        worker = threading.Thread(
            target=self._producer_loop,
            args=(cap,),
            name=f"ATLAS-ThreadedCamera-{self._camera_index}",
            daemon=True,
        )
        self._thread = worker
        self._started = True
        try:
            worker.start()
        except Exception:
            self._started = False
            self._thread = None
            try:
                cap.release()
            except Exception:
                pass
            raise
        return self

    def _record_failure_and_should_abort(self, is_invalid_frame: bool = False) -> bool:
        """Record a read/validation failure; return True when max retries exceeded."""
        with self._lock:
            if is_invalid_frame:
                self._invalid_frames += 1
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._max_consecutive_failures:
                self._camera_lost = True
                self._fault_reason = "CAMERA_LOST"
                # Fail closed: clear latest snapshot so stale frames cannot be dispatched (R08, R12).
                self._latest_frame = None
                self._latest_consumed = True
                self._cond.notify_all()
                return True
        if self._retry_delay_s > 0.0:
            self._stop_event.wait(timeout=self._retry_delay_s)
        return self._stop_event.is_set()

    def _producer_loop(self, initial_cap: Any) -> None:
        """Background producer owning `cap` exclusively until stop or CAMERA_LOST."""
        cap: Optional[Any] = initial_cap
        reopen_threshold = max(2, self._max_consecutive_failures // 2)
        try:
            while not self._stop_event.is_set():
                if cap is None:
                    try:
                        cap, diag = configure_and_open_capture(
                            camera_index=self._camera_index,
                            width=self._width,
                            height=self._height,
                            target_fps=self._target_fps,
                            buffer_size=self._buffer_size,
                            prefer_mjpg=self._prefer_mjpg,
                            backend_preference=self._backend_preference,
                            capture_factory=self._capture_factory,
                            platform=self._platform,
                        )
                        with self._lock:
                            self._diagnostics = diag
                    except Exception:
                        cap = None
                        if self._record_failure_and_should_abort():
                            break
                        continue

                try:
                    ok, raw_bgr = cap.read()
                    ts = float(self._monotonic_fn())
                except Exception:
                    ok, raw_bgr = False, None
                    ts = float(self._monotonic_fn())

                if self._stop_event.is_set():
                    break

                if not ok or raw_bgr is None:
                    should_abort = self._record_failure_and_should_abort()
                    if should_abort:
                        break
                    with self._lock:
                        failures = self._consecutive_failures
                    if failures >= reopen_threshold and cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                    continue

                try:
                    validate_bgr_frame(raw_bgr)
                except ValueError:
                    if self._record_failure_and_should_abort(is_invalid_frame=True):
                        break
                    continue

                # Detach from OpenCV's internal driver buffer (reference replacement, SEN-T09).
                if self._flip_horizontal:
                    bgr = cv2.flip(raw_bgr, 1)
                else:
                    bgr = raw_bgr.copy()
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Enforce read-only tensor snapshots across thread boundary (R05, SEN-T09).
                bgr.flags.writeable = False
                rgb.flags.writeable = False

                self._next_frame_id += 1
                frame = CameraFrame(
                    frame_id=self._next_frame_id,
                    timestamp=ts,
                    bgr=bgr,
                    rgb=rgb,
                )

                # Lock covers pointer swap and scalar counters only (< 1 us).
                with self._lock:
                    if self._latest_frame is not None and not self._latest_consumed:
                        self._dropped_frames += 1
                    self._latest_frame = frame
                    self._latest_consumed = False
                    self._frames_captured += 1
                    self._consecutive_failures = 0
                    actual_res = (int(bgr.shape[1]), int(bgr.shape[0]))
                    if (
                        self._diagnostics is not None
                        and self._diagnostics.actual_resolution != actual_res
                    ):
                        self._diagnostics = CameraDiagnostics(
                            backend_name=self._diagnostics.backend_name,
                            requested_resolution=self._diagnostics.requested_resolution,
                            actual_resolution=actual_res,
                            requested_fps=self._diagnostics.requested_fps,
                            reported_fps=self._diagnostics.reported_fps,
                            prefer_mjpg=self._diagnostics.prefer_mjpg,
                            reported_fourcc=self._diagnostics.reported_fourcc,
                            buffer_size_set_accepted=self._diagnostics.buffer_size_set_accepted,
                            reported_buffer_size=self._diagnostics.reported_buffer_size,
                        )
                    self._cond.notify_all()
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def read_latest(self, last_seen_id: int = -1) -> Optional[CameraFrame]:
        """Return latest distinct `CameraFrame` in <0.2 ms, or `None` if unchanged/lost.

        Never returns a frame with `frame_id <= last_seen_id` and fails closed
        (`None`) if `camera_lost` has latched (R06, R08, R12).
        """
        with self._lock:
            if self._camera_lost or self._latest_frame is None:
                return None
            if self._latest_frame.frame_id <= last_seen_id:
                return None
            self._latest_consumed = True
            return self._latest_frame

    def wait_for_next_frame(
        self, last_seen_id: int = -1, timeout_s: float = 0.1
    ) -> bool:
        """Block on kernel condition variable until a frame > `last_seen_id` arrives.

        Eliminates Windows' 15.625 ms `time.sleep` polling quantization (`DEF-003`)
        with zero CPU busy-waiting when a consumer finishes inference early.

        Returns:
            `True` if a fresh frame (`frame_id > last_seen_id`) is ready; `False`
            on timeout, stop, or `camera_lost`.
        """
        if timeout_s < 0.0:
            raise ValueError(f"timeout_s must be >= 0.0, got {timeout_s}.")
        with self._cond:
            if (
                not self._camera_lost
                and not self._stop_event.is_set()
                and self._latest_frame is not None
                and self._latest_frame.frame_id > last_seen_id
            ):
                return True
            if self._camera_lost or self._stop_event.is_set():
                return False
            self._cond.wait(timeout=timeout_s)
            return (
                not self._camera_lost
                and not self._stop_event.is_set()
                and self._latest_frame is not None
                and self._latest_frame.frame_id > last_seen_id
            )

    def stop(self, timeout_s: Optional[float] = None) -> None:
        """Signal producer thread to stop, join cleanly, and release camera resources.

        Raises:
            TimeoutError: With `STOPPED` prefix if the native capture driver remains
                blocked past `timeout_s` (SAD.md, API_SPECIFICATION.md).
        """
        deadline = self._stop_timeout_s if timeout_s is None else float(timeout_s)
        if deadline <= 0.0:
            raise ValueError(f"timeout_s must be > 0.0, got {deadline}.")

        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        worker = self._thread
        if worker is None:
            self._started = False
            return

        if worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=deadline)

        if worker.is_alive():
            with self._lock:
                self._fault_reason = "STOP_TIMEOUT"
                self._camera_lost = True
                self._latest_frame = None
            raise TimeoutError(
                f"STOPPED: Camera worker thread did not terminate within {deadline:.2f}s "
                "(native capture driver blocked)."
            )

        self._thread = None
        self._started = False

    def __enter__(self) -> "ThreadedCamera":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
