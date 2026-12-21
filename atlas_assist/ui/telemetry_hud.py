"""Week 2: Live video telemetry, rolling FPS, and latency HUD.

Provides `TelemetryHUD` for sub-0.5 ms per-frame diagnostic overlay rendering
and bounded latency distribution tracking (`mean`, `p95`, `p99`) using a single
high-resolution monotonic benchmark clock domain (`time.perf_counter_ns`, R07).

Metric separation (OD02, R17):
- `frame_dt_ms`     : Wall-clock inter-frame loop period (`t_now - t_prev`),
                      driving rolling throughput (`FPS`).
- `hud_draw_ms`     : Pure CPU time spent inside `TelemetryHUD.draw()`.
- `capture_read_ms` : Blocking camera `cap.read()` wait time in the CLI demo.
End-to-end user action latency (camera exposure/USB age, 160 ms FSM persistence,
OS dispatch, display scanout) is distinct and never claimed from loop timing.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import math
import sys
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from atlas_assist.sensing.frame_inspector import (
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    open_camera_with_fallback,
)

DEFAULT_EMA_ALPHA: float = 0.1
DEFAULT_HISTORY_SIZE: int = 300
WINDOW_NAME: str = "ATLAS-Assist W02 - Telemetry HUD [DRY-RUN / NO INPUT]"

_HUD_BG_BGR: tuple[int, int, int] = (18, 22, 28)
_HUD_BORDER_BGR: tuple[int, int, int] = (75, 85, 99)
_HUD_TEXT_PRIMARY_BGR: tuple[int, int, int] = (245, 247, 250)
_HUD_TEXT_SECONDARY_BGR: tuple[int, int, int] = (203, 213, 225)
_ACCENT_READY_BGR: tuple[int, int, int] = (83, 200, 0)  # Emerald (>= 28 FPS)
_ACCENT_WARN_BGR: tuple[int, int, int] = (0, 176, 255)  # Amber (< 28 FPS)
_ACCENT_INIT_BGR: tuple[int, int, int] = (130, 140, 155)  # Slate (frame 1 / 0 FPS)


@dataclass(frozen=True)
class TelemetryMetrics:
    """Immutable snapshot of current per-frame timing and smoothed FPS."""

    dt_ms: float
    rolling_fps: float
    sample_count: int


@dataclass(frozen=True)
class LatencyStats:
    """Summary percentiles (in milliseconds) over a bounded window of frames."""

    count: int
    mean_ms: float
    min_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


def _validate_bgr_frame(frame: Any) -> None:
    """Validate that `frame` is a non-empty 3-channel uint8 BGR NumPy array."""
    if not isinstance(frame, np.ndarray):
        raise ValueError("INVALID_FRAME: Expected frame_bgr to be a numpy.ndarray.")
    if frame.dtype != np.uint8:
        raise ValueError(
            f"INVALID_FRAME: Expected uint8 frame_bgr, got dtype={frame.dtype}."
        )
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"INVALID_FRAME: Expected (H, W, 3) frame_bgr, got shape={frame.shape}."
        )
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError(
            f"INVALID_FRAME: Expected positive spatial dimensions, got shape={frame.shape}."
        )


def compute_latency_stats(samples_ms: Sequence[float]) -> LatencyStats:
    """Compute deterministic mean, min, p50, p95, p99, and max over `samples_ms`.

    Raises:
        ValueError: If `samples_ms` is empty or contains negative/non-finite values.
    """
    if len(samples_ms) == 0:
        raise ValueError("EMPTY_SAMPLES: Cannot compute latency stats on 0 samples.")
    arr = np.asarray(samples_ms, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(
            "INVALID_SAMPLES: Latency samples must be finite and non-negative."
        )
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return LatencyStats(
        count=int(arr.size),
        mean_ms=float(np.mean(arr)),
        min_ms=float(np.min(arr)),
        p50_ms=float(p50),
        p95_ms=float(p95),
        p99_ms=float(p99),
        max_ms=float(np.max(arr)),
    )


class TelemetryHUD:
    """Tracks per-frame latency (`dt_ms`) and renders a sub-0.5 ms diagnostic HUD."""

    def __init__(
        self,
        alpha: float = DEFAULT_EMA_ALPHA,
        history_size: int = DEFAULT_HISTORY_SIZE,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
            raise ValueError(f"INVALID_ALPHA: alpha must be finite, got {alpha!r}.")
        if alpha <= 0.0 or alpha > 1.0:
            raise ValueError(
                f"INVALID_ALPHA: alpha must be in (0.0, 1.0], got {alpha}."
            )
        if history_size <= 0:
            raise ValueError(
                f"INVALID_HISTORY: history_size must be > 0, got {history_size}."
            )

        self._alpha: float = float(alpha)
        self._clock_ns: Callable[[], int] = clock_ns
        self._last_tick_ns: Optional[int] = None
        self._last_dt_ms: float = 0.0
        self._rolling_fps: float = 0.0
        self._fps_initialized: bool = False
        self._dt_history_ms: deque[float] = deque(maxlen=history_size)
        self._draw_history_ms: deque[float] = deque(maxlen=history_size)
        self._render_buf: Optional[np.ndarray] = None

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def last_dt_ms(self) -> float:
        return self._last_dt_ms

    @property
    def rolling_fps(self) -> float:
        return self._rolling_fps

    @property
    def sample_count(self) -> int:
        return len(self._dt_history_ms)

    def reset(self) -> None:
        """Clear timing state and bounded sample histories."""
        self._last_tick_ns = None
        self._last_dt_ms = 0.0
        self._rolling_fps = 0.0
        self._fps_initialized = False
        self._dt_history_ms.clear()
        self._draw_history_ms.clear()

    def record_dt_ms(
        self, dt_ms: float, *, include_in_history: bool = True
    ) -> TelemetryMetrics:
        """Update smoothed FPS from an explicit non-negative `dt_ms` sample.

        Handles `dt_ms == 0.0` safely without ZeroDivisionError or fake FPS (UI03).
        """
        if not isinstance(dt_ms, (int, float)) or not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(
                f"INVALID_DT: dt_ms must be finite and >= 0.0, got {dt_ms!r}."
            )

        dt_val = float(dt_ms)
        self._last_dt_ms = dt_val

        if dt_val > 1e-9:
            inst_fps = 1000.0 / dt_val
            if not self._fps_initialized:
                self._rolling_fps = inst_fps
                self._fps_initialized = True
            else:
                self._rolling_fps = (
                    self._alpha * inst_fps + (1.0 - self._alpha) * self._rolling_fps
                )
            if include_in_history:
                self._dt_history_ms.append(dt_val)

        return TelemetryMetrics(
            dt_ms=self._last_dt_ms,
            rolling_fps=self._rolling_fps,
            sample_count=len(self._dt_history_ms),
        )

    def tick(self) -> TelemetryMetrics:
        """Measure elapsed inter-frame `dt_ms` since the previous `tick()`."""
        now_ns = int(self._clock_ns())
        if self._last_tick_ns is None:
            self._last_tick_ns = now_ns
            self._last_dt_ms = 0.0
            return TelemetryMetrics(
                dt_ms=0.0,
                rolling_fps=self._rolling_fps,
                sample_count=len(self._dt_history_ms),
            )

        delta_ns = now_ns - self._last_tick_ns
        if delta_ns < 0:
            raise ValueError(
                f"NON_MONOTONIC_CLOCK: clock_ns moved backwards by {delta_ns} ns."
            )
        self._last_tick_ns = now_ns
        dt_ms = delta_ns * 1e-6
        return self.record_dt_ms(dt_ms, include_in_history=(delta_ns > 0))

    def get_frame_dt_stats(self) -> Optional[LatencyStats]:
        """Return latency statistics over recorded inter-frame `dt_ms` intervals."""
        if not self._dt_history_ms:
            return None
        return compute_latency_stats(list(self._dt_history_ms))

    def get_draw_overhead_stats(self) -> Optional[LatencyStats]:
        """Return CPU execution time statistics for `draw()` calls (`PERF-T04`)."""
        if not self._draw_history_ms:
            return None
        return compute_latency_stats(list(self._draw_history_ms))

    def draw(
        self,
        frame_bgr: np.ndarray,
        extra_status: str = "",
        *,
        dt_ms: Optional[float] = None,
        copy_output: bool = False,
    ) -> np.ndarray:
        """Render a crisp top-left telemetry HUD without mutating `frame_bgr`.

        Reuses a pre-allocated internal `(H, W, 3)` `uint8` display canvas by default
        (`copy_output=False`) to eliminate per-frame 921.6 KiB Windows `VirtualAlloc`
        page-fault churn while keeping `frame_bgr` completely untouched (R05).

        Args:
            frame_bgr: Source `(H, W, 3)` `uint8` BGR image (never mutated in place).
            extra_status: Optional plain-ASCII operational status string.
            dt_ms: Optional pre-measured frame duration in ms; if `None`, `tick()`
                is invoked automatically using the HUD's monotonic benchmark clock.
            copy_output: Set `True` only if the caller retains multiple returned HUD
                frames simultaneously across calls instead of passing straight to `imshow`.

        Returns:
            `(H, W, 3)` `uint8` BGR frame with top-left HUD bar rendered.
        """
        t_draw_start_ns = int(self._clock_ns())
        _validate_bgr_frame(frame_bgr)

        if dt_ms is None:
            metrics = self.tick()
        else:
            metrics = self.record_dt_ms(dt_ms)

        h, w, _ = frame_bgr.shape
        if copy_output:
            out = frame_bgr.copy()
        else:
            if self._render_buf is None or self._render_buf.shape != frame_bgr.shape:
                self._render_buf = np.empty_like(frame_bgr)
            out = self._render_buf
            np.copyto(out, frame_bgr)

        has_extra = bool(extra_status)
        pad_x = min(8, max(0, (w - 4) // 4))
        pad_y = min(8, max(0, (h - 4) // 4))
        desired_h = 56 if has_extra else 34
        box_y0 = pad_y
        box_y1 = min(h, box_y0 + desired_h)
        box_x0 = pad_x

        fps_str = f"{metrics.rolling_fps:5.1f}" if self._fps_initialized else "  0.0"
        primary_line = (
            f"FPS: {fps_str} | Latency: {metrics.dt_ms:5.1f} ms | Res: {w}x{h}"
        )
        secondary_line = extra_status[:68] if has_extra else ""

        max_chars = max(len(primary_line), len(secondary_line))
        desired_w = max(360, int(max_chars * 9.2) + 24)
        box_x1 = min(w, box_x0 + desired_w)

        if box_y1 > box_y0 and box_x1 > box_x0:
            # Compiled C++ cv2.rectangle avoids Python tuple->int64 ndarray allocations.
            cv2.rectangle(
                out,
                (box_x0, box_y0),
                (box_x1 - 1, box_y1 - 1),
                _HUD_BG_BGR,
                cv2.FILLED,
            )
            cv2.rectangle(
                out,
                (box_x0, box_y0),
                (box_x1 - 1, box_y1 - 1),
                _HUD_BORDER_BGR,
                1,
            )

            # 4px left status strip (always paired with explicit numeric FPS text).
            accent_w = min(4, box_x1 - box_x0)
            if not self._fps_initialized:
                accent_color = _HUD_BORDER_BGR if accent_w < 2 else _ACCENT_INIT_BGR
            elif metrics.rolling_fps >= 28.0:
                accent_color = _ACCENT_READY_BGR
            else:
                accent_color = _ACCENT_WARN_BGR
            cv2.rectangle(
                out,
                (box_x0, box_y0),
                (box_x0 + accent_w - 1, box_y1 - 1),
                accent_color,
                cv2.FILLED,
            )

            if (box_y1 - box_y0) >= 22 and (box_x1 - box_x0) >= 80:
                cv2.putText(
                    out,
                    primary_line,
                    (box_x0 + 12, box_y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    _HUD_TEXT_PRIMARY_BGR,
                    1,
                    cv2.LINE_8,
                )
            if has_extra and (box_y1 - box_y0) >= 46 and (box_x1 - box_x0) >= 80:
                cv2.putText(
                    out,
                    secondary_line,
                    (box_x0 + 12, box_y0 + 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    _HUD_TEXT_SECONDARY_BGR,
                    1,
                    cv2.LINE_8,
                )

        t_draw_end_ns = int(self._clock_ns())
        draw_elapsed_ns = t_draw_end_ns - t_draw_start_ns
        if draw_elapsed_ns >= 0:
            self._draw_history_ms.append(draw_elapsed_ns * 1e-6)

        return out


def format_telemetry_report(
    *,
    backend_name: str,
    actual_resolution: tuple[int, int],
    simulate_delay_ms: float,
    frames_rendered: int,
    loop_stats: Optional[LatencyStats],
    capture_stats: Optional[LatencyStats],
    draw_stats: Optional[LatencyStats],
) -> str:
    """Format exit telemetry report explicitly separating loop, capture, and HUD compute."""
    w, h = actual_resolution
    lines = [
        "[ATLAS-Assist W02 Telemetry Summary]",
        f"  camera_backend     : {backend_name}",
        f"  actual_resolution  : {w}x{h}",
        f"  simulate_delay_ms  : {simulate_delay_ms:.1f}",
        f"  unique_frames_read : {frames_rendered}",
    ]
    if loop_stats is not None:
        eff_fps = 1000.0 / loop_stats.mean_ms if loop_stats.mean_ms > 1e-9 else 0.0
        lines.append(
            f"  frame_loop_dt_ms   : n={loop_stats.count}, "
            f"mean={loop_stats.mean_ms:.3f}, p95={loop_stats.p95_ms:.3f}, "
            f"p99={loop_stats.p99_ms:.3f}, min={loop_stats.min_ms:.3f}, "
            f"max={loop_stats.max_ms:.3f} (effective_mean_fps={eff_fps:.2f})"
        )
    else:
        lines.append("  frame_loop_dt_ms   : insufficient frames (<2) for interval stats")

    if capture_stats is not None:
        lines.append(
            f"  capture_read_ms    : n={capture_stats.count}, "
            f"mean={capture_stats.mean_ms:.3f}, p95={capture_stats.p95_ms:.3f}, "
            f"p99={capture_stats.p99_ms:.3f}"
        )
    if draw_stats is not None:
        lines.append(
            f"  hud_draw_ms        : n={draw_stats.count}, "
            f"mean={draw_stats.mean_ms:.3f}, p95={draw_stats.p95_ms:.3f}, "
            f"p99={draw_stats.p99_ms:.3f} (target < 0.500 ms)"
        )
    lines.append(
        "  metric_note (R17)  : Loop period and HUD compute exclude camera sensor "
        "exposure, 160 ms FSM dwell, and display scanout latency."
    )
    return "\n".join(lines)


def _is_window_closed(
    window_name: str,
    imshow_fn: Callable[[str, np.ndarray], None],
    window_visible_fn: Optional[Callable[[str], bool]],
) -> bool:
    if window_visible_fn is not None:
        return not window_visible_fn(window_name)
    if imshow_fn is cv2.imshow:
        try:
            return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1.0
        except cv2.error:
            return True
    return False


def run_telemetry_demo(
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    simulate_delay_ms: float = 0.0,
    alpha: float = DEFAULT_EMA_ALPHA,
    stats_window: int = DEFAULT_HISTORY_SIZE,
    max_frames: Optional[int] = None,
    window_name: str = WINDOW_NAME,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    imshow_fn: Callable[[str, np.ndarray], None] = cv2.imshow,
    wait_key_fn: Callable[[int], int] = cv2.waitKey,
    destroy_windows_fn: Callable[[], None] = cv2.destroyAllWindows,
    window_visible_fn: Optional[Callable[[str], bool]] = None,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    sleep_fn: Callable[[float], None] = time.sleep,
    output_fn: Callable[[str], None] = print,
    platform: Optional[str] = None,
) -> int:
    """Run Week 2 live telemetry HUD demo and print 300-frame latency statistics on exit."""
    if not math.isfinite(simulate_delay_ms) or simulate_delay_ms < 0.0:
        raise ValueError(
            f"simulate_delay_ms must be finite and >= 0.0, got {simulate_delay_ms}."
        )
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive when specified, got {max_frames}.")

    hud = TelemetryHUD(alpha=alpha, history_size=stats_window, clock_ns=clock_ns)
    capture_times_ms: deque[float] = deque(maxlen=stats_window)

    cap: Optional[Any] = None
    window_created = False
    try:
        cap, backend_name = open_camera_with_fallback(
            camera_index=camera_index,
            width=width,
            height=height,
            capture_factory=capture_factory,
            platform=platform,
        )
    except (RuntimeError, ValueError) as exc:
        output_fn(f"[ERROR] {exc}")
        return 1

    frames_rendered = 0
    actual_res: tuple[int, int] = (width, height)
    exit_code = 0
    try:
        while True:
            t_cap0 = int(clock_ns())
            ok, frame_bgr = cap.read()
            t_cap1 = int(clock_ns())

            if not ok or frame_bgr is None:
                output_fn(
                    "[ERROR] CAMERA_LOST: Camera stream ended or failed to return a frame."
                )
                exit_code = 1
                break

            try:
                _validate_bgr_frame(frame_bgr)
            except ValueError as exc:
                output_fn(f"[ERROR] {exc}")
                exit_code = 1
                break

            if t_cap1 >= t_cap0:
                capture_times_ms.append((t_cap1 - t_cap0) * 1e-6)

            actual_res = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))

            if simulate_delay_ms > 0.0:
                sleep_fn(simulate_delay_ms / 1000.0)

            next_samples = min(stats_window, max(0, frames_rendered))
            status_text = (
                f"DRY-RUN | delay={simulate_delay_ms:.0f}ms | "
                f"window={next_samples}/{stats_window} [q/ESC: exit]"
            )
            annotated = hud.draw(frame_bgr, extra_status=status_text)

            imshow_fn(window_name, annotated)
            window_created = True
            frames_rendered += 1

            key = wait_key_fn(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break

            if _is_window_closed(window_name, imshow_fn, window_visible_fn):
                break

            if max_frames is not None and frames_rendered >= max_frames:
                break
    except KeyboardInterrupt:
        exit_code = 0
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if window_created:
            try:
                destroy_windows_fn()
            except Exception:
                pass

    if frames_rendered > 0:
        cap_stats = (
            compute_latency_stats(list(capture_times_ms))
            if capture_times_ms
            else None
        )
        output_fn(
            format_telemetry_report(
                backend_name=backend_name,
                actual_resolution=actual_res,
                simulate_delay_ms=simulate_delay_ms,
                frames_rendered=frames_rendered,
                loop_stats=hud.get_frame_dt_stats(),
                capture_stats=cap_stats,
                draw_stats=hud.get_draw_overhead_stats(),
            )
        )

    return exit_code


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ATLAS-Assist Week 2: Live video telemetry HUD and 300-frame latency logger."
        )
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV webcam device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_FRAME_WIDTH,
        help=f"Nominal capture width in pixels (default: {DEFAULT_FRAME_WIDTH}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_FRAME_HEIGHT,
        help=f"Nominal capture height in pixels (default: {DEFAULT_FRAME_HEIGHT}).",
    )
    parser.add_argument(
        "--simulate-delay-ms",
        type=float,
        default=0.0,
        help=(
            "Artificial per-frame sleep in milliseconds (e.g. 35) to observe "
            "synchronous webcam buffer lag (default: 0)."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_EMA_ALPHA,
        help=f"Rolling FPS exponential smoothing factor in (0, 1] (default: {DEFAULT_EMA_ALPHA}).",
    )
    parser.add_argument(
        "--stats-window",
        type=int,
        default=DEFAULT_HISTORY_SIZE,
        help=f"Bounded frame interval window for mean/p95/p99 summary (default: {DEFAULT_HISTORY_SIZE}).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            "Optional frame limit for bounded runs (e.g. --max-frames 301 logs "
            "exactly 300 inter-frame intervals and exits)."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -m atlas_assist.ui.telemetry_hud`."""
    args = _build_arg_parser().parse_args(argv)
    return run_telemetry_demo(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        simulate_delay_ms=args.simulate_delay_ms,
        alpha=args.alpha,
        stats_window=args.stats_window,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
