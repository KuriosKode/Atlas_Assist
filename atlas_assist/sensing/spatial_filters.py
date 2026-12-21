"""Week 4: Spatial filtering cost benchmark and interactive side-by-side preview.

Evaluates `cv2.GaussianBlur`, `cv2.medianBlur`, and `cv2.bilateralFilter`
across kernel sizes `(3, 5, 9)` on 200 distinct live frames from `ThreadedCamera`
using `time.perf_counter_ns()` (R07), identifies which configurations fit within
a 3.0 ms preprocessing budget (leaving >=30.3 ms of the 33.3 ms 30 FPS budget
for MediaPipe inference, 1-Euro filtering, FSM, and dispatch), and provides a
keyboard-toggleable side-by-side preview (`1` Raw, `2` Gaussian, `3` Median,
`4` Bilateral, `k` cycle kernel 3/5/9, `q`/ESC exit).

Note (R04): Spatial smoothing comparison is an empirical preprocessing cost
study; filters that exceed the budget or degrade landmark sharpness are not
forced into the production inference hot path without profile evidence (R22).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from atlas_assist.sensing.frame_inspector import (
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    validate_bgr_frame,
)
from atlas_assist.sensing.threaded_camera import ThreadedCamera
from atlas_assist.ui.telemetry_hud import LatencyStats, compute_latency_stats

KERNEL_SIZES: tuple[int, int, int] = (3, 5, 9)
DEFAULT_BENCHMARK_FRAMES: int = 200
DEFAULT_PREPROC_BUDGET_MS: float = 3.0
FRAME_BUDGET_30FPS_MS: float = 1000.0 / 30.0
BILATERAL_SIGMA_COLOR: float = 75.0
BILATERAL_SIGMA_SPACE: float = 75.0
WINDOW_NAME: str = "ATLAS-Assist W04 - Spatial Filters [1:Raw 2:Gauss 3:Med 4:Bilat k:Kernel q/ESC:Exit]"

_HEADER_BG_BGR: tuple[int, int, int] = (18, 22, 28)
_HEADER_TEXT_BGR: tuple[int, int, int] = (245, 247, 250)
_DIVIDER_BGR: tuple[int, int, int] = (90, 100, 115)
_PASS_ACCENT_BGR: tuple[int, int, int] = (83, 200, 0)
_OVER_ACCENT_BGR: tuple[int, int, int] = (0, 140, 255)


class SpatialFilterMode(Enum):
    """Selectable spatial filter modes (`1`–`4` in live preview)."""

    RAW = "Raw"
    GAUSSIAN = "GaussianBlur"
    MEDIAN = "medianBlur"
    BILATERAL = "bilateralFilter"


BENCHMARK_FILTERS: tuple[SpatialFilterMode, ...] = (
    SpatialFilterMode.GAUSSIAN,
    SpatialFilterMode.MEDIAN,
    SpatialFilterMode.BILATERAL,
)


@dataclass(frozen=True)
class FilterBenchmarkEntry:
    """Measured execution cost for one `(filter_mode, kernel_size)` configuration."""

    filter_mode: SpatialFilterMode
    kernel_size: int
    stats_ms: LatencyStats
    budget_ms: float
    fits_budget: bool


@dataclass(frozen=True)
class SpatialFilterBenchmarkReport:
    """Complete 200-frame benchmark report across all spatial filters and kernels."""

    unique_frames: int
    resolution: tuple[int, int]
    backend_name: str
    budget_ms: float
    entries: tuple[FilterBenchmarkEntry, ...]


def validate_kernel_size(kernel_size: Any) -> int:
    """Validate that `kernel_size` is an odd integer >= 3."""
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
        raise ValueError(
            f"INVALID_KERNEL: kernel_size must be an odd int >= 3, got {kernel_size!r}."
        )
    if kernel_size < 3 or (kernel_size % 2) == 0:
        raise ValueError(
            f"INVALID_KERNEL: kernel_size must be an odd int >= 3, got {kernel_size}."
        )
    return kernel_size


def apply_spatial_filter(
    frame_bgr: np.ndarray,
    mode: SpatialFilterMode,
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply `mode` with `kernel_size` to `frame_bgr` without mutating the source tensor.

    Returns:
        `(H, W, 3)` `uint8` BGR tensor. For `SpatialFilterMode.RAW`, returns a
        copy so callers always receive a writable, non-aliasing `uint8` output.
    """
    validate_bgr_frame(frame_bgr)
    if not isinstance(mode, SpatialFilterMode):
        raise ValueError(f"INVALID_FILTER: Unsupported filter mode {mode!r}.")
    k = validate_kernel_size(kernel_size)

    if mode is SpatialFilterMode.RAW:
        return frame_bgr.copy()
    if mode is SpatialFilterMode.GAUSSIAN:
        return cv2.GaussianBlur(frame_bgr, (k, k), sigmaX=0)
    if mode is SpatialFilterMode.MEDIAN:
        return cv2.medianBlur(frame_bgr, k)
    if mode is SpatialFilterMode.BILATERAL:
        return cv2.bilateralFilter(
            frame_bgr,
            d=k,
            sigmaColor=BILATERAL_SIGMA_COLOR,
            sigmaSpace=BILATERAL_SIGMA_SPACE,
        )
    raise ValueError(f"INVALID_FILTER: Unhandled filter mode {mode!r}.")


def build_side_by_side_preview(
    raw_bgr: np.ndarray,
    filtered_bgr: np.ndarray,
    mode: SpatialFilterMode,
    kernel_size: int,
    filter_dt_ms: float,
    budget_ms: float = DEFAULT_PREPROC_BUDGET_MS,
    out_canvas: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose a `(H, 2*W, 3)` `uint8` side-by-side comparison canvas without mutating inputs."""
    validate_bgr_frame(raw_bgr)
    validate_bgr_frame(filtered_bgr)
    if raw_bgr.shape != filtered_bgr.shape:
        raise ValueError(
            f"Preview shape mismatch: raw={raw_bgr.shape} vs filtered={filtered_bgr.shape}."
        )

    h, w, _ = raw_bgr.shape
    expected_shape = (h, 2 * w, 3)
    if (
        out_canvas is None
        or out_canvas.shape != expected_shape
        or out_canvas.dtype != np.uint8
    ):
        canvas = np.empty(expected_shape, dtype=np.uint8)
    else:
        canvas = out_canvas

    np.copyto(canvas[:, 0:w], raw_bgr)
    np.copyto(canvas[:, w : 2 * w], filtered_bgr)

    banner_h = min(32, h)
    cv2.rectangle(canvas, (0, 0), (2 * w - 1, banner_h - 1), _HEADER_BG_BGR, cv2.FILLED)

    fits = filter_dt_ms <= budget_ms
    accent = _PASS_ACCENT_BGR if fits else _OVER_ACCENT_BGR
    cv2.rectangle(canvas, (w, 0), (min(2 * w - 1, w + 4), banner_h - 1), accent, cv2.FILLED)
    canvas[:, w : w + 1] = _DIVIDER_BGR

    if banner_h >= 22 and w >= 120:
        left_label = f"RAW [1:Raw 2:Gauss 3:Med 4:Bilat | k:Kernel | q/ESC:Exit]"
        budget_tag = "OK <=3ms" if fits else "OVER >3ms"
        k_label = "-" if mode is SpatialFilterMode.RAW else f"{kernel_size}x{kernel_size}"
        right_label = (
            f"{mode.value} (k={k_label}) | {filter_dt_ms:.2f} ms [{budget_tag}]"
        )
        cv2.putText(
            canvas,
            left_label[:64],
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            _HEADER_TEXT_BGR,
            1,
            cv2.LINE_8,
        )
        cv2.putText(
            canvas,
            right_label[:64],
            (w + 12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            _HEADER_TEXT_BGR,
            1,
            cv2.LINE_8,
        )

    return canvas


def benchmark_spatial_filters_on_camera(
    cam: ThreadedCamera,
    *,
    num_frames: int = DEFAULT_BENCHMARK_FRAMES,
    warmup_frames: int = 5,
    kernel_sizes: Sequence[int] = KERNEL_SIZES,
    budget_ms: float = DEFAULT_PREPROC_BUDGET_MS,
    frame_timeout_s: float = 3.0,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> SpatialFilterBenchmarkReport:
    """Measure all `(Gaussian, Median, Bilateral) x kernel_sizes` on `num_frames` unique live frames.

    Evaluates all filter/kernel combinations on each distinct hardware frame so
    scene content and illumination are identical across every configuration.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {num_frames}.")
    if warmup_frames < 0:
        raise ValueError(f"warmup_frames must be >= 0, got {warmup_frames}.")
    if budget_ms <= 0.0:
        raise ValueError(f"budget_ms must be > 0, got {budget_ms}.")
    validated_kernels = tuple(validate_kernel_size(k) for k in kernel_sizes)
    if not validated_kernels:
        raise ValueError("kernel_sizes must not be empty.")

    samples: dict[tuple[SpatialFilterMode, int], list[float]] = {
        (f_mode, k): [] for f_mode in BENCHMARK_FILTERS for k in validated_kernels
    }

    last_id = -1
    actual_res = (DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT)

    def _next_distinct_frame() -> np.ndarray:
        nonlocal last_id, actual_res
        deadline = time.perf_counter() + frame_timeout_s
        while True:
            frame = cam.read_latest(last_seen_id=last_id)
            if frame is not None:
                last_id = frame.frame_id
                actual_res = (int(frame.bgr.shape[1]), int(frame.bgr.shape[0]))
                return frame.bgr
            if cam.camera_lost:
                raise RuntimeError("CAMERA_LOST: Camera disconnected during spatial filter benchmark.")
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                raise TimeoutError("Timed out waiting for distinct camera frame in spatial filter benchmark.")
            cam.wait_for_next_frame(last_seen_id=last_id, timeout_s=min(0.05, rem))

    # Warm up OpenCV SIMD dispatch kernels before recording timed samples.
    for _ in range(warmup_frames):
        warm_bgr = _next_distinct_frame()
        for f_mode in BENCHMARK_FILTERS:
            for k in validated_kernels:
                _ = apply_spatial_filter(warm_bgr, f_mode, k)

    for _ in range(num_frames):
        live_bgr = _next_distinct_frame()
        for f_mode in BENCHMARK_FILTERS:
            for k in validated_kernels:
                t0 = int(clock_ns())
                _ = apply_spatial_filter(live_bgr, f_mode, k)
                t1 = int(clock_ns())
                samples[(f_mode, k)].append(max(0.0, (t1 - t0) * 1e-6))

    entries: list[FilterBenchmarkEntry] = []
    for f_mode in BENCHMARK_FILTERS:
        for k in validated_kernels:
            stats = compute_latency_stats(samples[(f_mode, k)])
            entries.append(
                FilterBenchmarkEntry(
                    filter_mode=f_mode,
                    kernel_size=k,
                    stats_ms=stats,
                    budget_ms=budget_ms,
                    fits_budget=(stats.mean_ms <= budget_ms),
                )
            )

    diag = cam.diagnostics
    backend_name = diag.backend_name if diag is not None else "UNKNOWN"
    return SpatialFilterBenchmarkReport(
        unique_frames=num_frames,
        resolution=actual_res,
        backend_name=backend_name,
        budget_ms=budget_ms,
        entries=tuple(entries),
    )


def format_spatial_filter_report(report: SpatialFilterBenchmarkReport) -> str:
    """Format 200-frame filter cost table and 3 ms preprocessing budget summary."""
    w, h = report.resolution
    lines = [
        "=" * 82,
        f"ATLAS-Assist Week 4: Spatial Filter Cost Benchmark ({report.unique_frames} Live Frames @ {w}x{h})",
        "=" * 82,
        f"Camera Backend       : {report.backend_name}",
        f"Preprocessing Budget : <= {report.budget_ms:.2f} ms (leaves >= {FRAME_BUDGET_30FPS_MS - report.budget_ms:.1f} ms of 33.3 ms 30-FPS frame)",
        "-" * 82,
        f"{'Filter':<18} | {'Kernel':<6} | {'Mean (ms)':>9} | {'p95 (ms)':>9} | {'p99 (ms)':>9} | {'% 33.3ms':>8} | {'3ms Budget':<10}",
        "-" * 82,
    ]

    within_budget: list[str] = []
    over_budget: list[str] = []

    for entry in report.entries:
        s = entry.stats_ms
        pct_frame = (s.mean_ms / FRAME_BUDGET_30FPS_MS) * 100.0
        verdict = "PASS" if entry.fits_budget else "EXCEEDS"
        k_str = f"{entry.kernel_size}x{entry.kernel_size}"
        tag = f"{entry.filter_mode.value}(k={entry.kernel_size}: {s.mean_ms:.3f} ms)"
        if entry.fits_budget:
            within_budget.append(tag)
        else:
            over_budget.append(tag)
        lines.append(
            f"{entry.filter_mode.value:<18} | {k_str:<6} | {s.mean_ms:>9.3f} | "
            f"{s.p95_ms:>9.3f} | {s.p99_ms:>9.3f} | {pct_frame:>7.1f}% | {verdict:<10}"
        )

    lines.append("-" * 82)
    lines.append(
        "Fits <= "
        f"{report.budget_ms:.1f} ms budget ({len(within_budget)}/{len(report.entries)}): "
        + (", ".join(within_budget) if within_budget else "None")
    )
    lines.append(
        "Exceeds > "
        f"{report.budget_ms:.1f} ms budget ({len(over_budget)}/{len(report.entries)}): "
        + (", ".join(over_budget) if over_budget else "None")
    )
    lines.append("=" * 82)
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


def run_spatial_filters_app(
    *,
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    backend_preference: str = "auto",
    benchmark_frames: int = DEFAULT_BENCHMARK_FRAMES,
    warmup_frames: int = 5,
    budget_ms: float = DEFAULT_PREPROC_BUDGET_MS,
    enable_preview: bool = True,
    preview_max_frames: Optional[int] = None,
    window_name: str = WINDOW_NAME,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    imshow_fn: Callable[[str, np.ndarray], None] = cv2.imshow,
    wait_key_fn: Callable[[int], int] = cv2.waitKey,
    destroy_windows_fn: Callable[[], None] = cv2.destroyAllWindows,
    window_visible_fn: Optional[Callable[[str], bool]] = None,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    output_fn: Callable[[str], None] = print,
    platform: Optional[str] = None,
) -> int:
    """Run 200-frame spatial filter benchmark on `ThreadedCamera` + optional live preview."""
    if preview_max_frames is not None and preview_max_frames <= 0:
        raise ValueError(
            f"preview_max_frames must be > 0 when specified, got {preview_max_frames}."
        )

    window_created = False
    try:
        with ThreadedCamera(
            camera_index=camera_index,
            width=width,
            height=height,
            backend_preference=backend_preference,
            capture_factory=capture_factory,
            platform=platform,
        ) as cam:
            report = benchmark_spatial_filters_on_camera(
                cam,
                num_frames=benchmark_frames,
                warmup_frames=warmup_frames,
                budget_ms=budget_ms,
                clock_ns=clock_ns,
            )
            output_fn(format_spatial_filter_report(report))

            if not enable_preview:
                return 0

            active_mode = SpatialFilterMode.GAUSSIAN
            kernel_idx = 1  # Default 5x5
            last_id = -1
            preview_canvas: Optional[np.ndarray] = None
            rendered = 0

            while True:
                frame = cam.read_latest(last_seen_id=last_id)
                if frame is None:
                    if cam.camera_lost:
                        output_fn("[ERROR] CAMERA_LOST: Camera disconnected during preview.")
                        return 1
                    cam.wait_for_next_frame(last_seen_id=last_id, timeout_s=0.05)
                    continue

                last_id = frame.frame_id
                k = KERNEL_SIZES[kernel_idx]
                t0 = int(clock_ns())
                filtered = apply_spatial_filter(frame.bgr, active_mode, k)
                t1 = int(clock_ns())
                dt_ms = max(0.0, (t1 - t0) * 1e-6)

                preview_canvas = build_side_by_side_preview(
                    raw_bgr=frame.bgr,
                    filtered_bgr=filtered,
                    mode=active_mode,
                    kernel_size=k,
                    filter_dt_ms=dt_ms,
                    budget_ms=budget_ms,
                    out_canvas=preview_canvas,
                )
                imshow_fn(window_name, preview_canvas)
                window_created = True
                rendered += 1

                key = wait_key_fn(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key == ord("1"):
                    active_mode = SpatialFilterMode.RAW
                elif key == ord("2"):
                    active_mode = SpatialFilterMode.GAUSSIAN
                elif key == ord("3"):
                    active_mode = SpatialFilterMode.MEDIAN
                elif key == ord("4"):
                    active_mode = SpatialFilterMode.BILATERAL
                elif key in (ord("k"), ord("K")):
                    kernel_idx = (kernel_idx + 1) % len(KERNEL_SIZES)

                if _is_window_closed(window_name, imshow_fn, window_visible_fn):
                    break
                if preview_max_frames is not None and rendered >= preview_max_frames:
                    break
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, TimeoutError, ValueError) as exc:
        output_fn(f"[ERROR] {exc}")
        return 1
    finally:
        if window_created:
            try:
                destroy_windows_fn()
            except Exception:
                pass
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ATLAS-Assist Week 4: 200-frame spatial filter cost benchmark "
            "and interactive side-by-side preview."
        )
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT)
    parser.add_argument(
        "--backend",
        choices=("auto", "dshow", "msmf", "default"),
        default="auto",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_BENCHMARK_FRAMES,
        help=f"Number of unique live frames for benchmark (default: {DEFAULT_BENCHMARK_FRAMES}).",
    )
    parser.add_argument(
        "--budget-ms",
        type=float,
        default=DEFAULT_PREPROC_BUDGET_MS,
        help=f"Target preprocessing latency budget in ms (default: {DEFAULT_PREPROC_BUDGET_MS}).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Run the 200-frame live camera benchmark and exit without opening the preview window.",
    )
    parser.add_argument(
        "--preview-max-frames",
        type=int,
        default=None,
        help="Optional bounded frame limit for the side-by-side preview window.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    return run_spatial_filters_app(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        backend_preference=args.backend,
        benchmark_frames=args.frames,
        budget_ms=args.budget_ms,
        enable_preview=not args.no_preview,
        preview_max_frames=args.preview_max_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
