"""Week 3 Benchmark: Single-Threaded VideoCapture vs. Decoupled ThreadedCamera.

Compares synchronous `cv2.VideoCapture` against `ThreadedCamera` (Subsystem 1A)
under a simulated 22 ms inference load (`AC01`, `PR-02`, `SEN-T04`, `SEN-T05`,
`PERF-T01`, `PERF-T03`, `PERF-T08`, `OD01`, `OD12`).

Guarantees (R16, R23):
- Counts ONLY distinct captured hardware frames (`frame_id` strictly increasing);
  duplicate reads are never counted as throughput.
- Reports actual hardware backend, negotiated resolution, FOURCC, driver FPS,
  buffer-size support, and scene mean luminance (diagnosing low-light UVC
  auto-exposure throttling such as `HW-OBS-001`).
- Separates `read_latest()` mailbox retrieval latency (<0.2 ms target) from
  inter-frame sensor arrival wait and monotonic frame age (`PERF-T08`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

# Ensure repository root is importable when executed as `python benchmarks/bench_week3_threading.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_assist.sensing.frame_inspector import (  # noqa: E402
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    validate_bgr_frame,
)
from atlas_assist.sensing.threaded_camera import (  # noqa: E402
    CameraDiagnostics,
    ThreadedCamera,
    configure_and_open_capture,
)
from atlas_assist.ui.telemetry_hud import (  # noqa: E402
    LatencyStats,
    compute_latency_stats,
)


@dataclass(frozen=True)
class SingleThreadBenchResult:
    """Measured results for synchronous single-threaded VideoCapture."""

    diagnostics: CameraDiagnostics
    scene_mean_luminance: float
    unique_frames: int
    elapsed_s: float
    mean_fps: float
    consumer_wait_stats_ms: LatencyStats
    simulated_load_stats_ms: LatencyStats
    frames_dropped: int  # Synchronous reader blocks rather than dropping in user space (0)


@dataclass(frozen=True)
class ThreadedBenchResult:
    """Measured results for decoupled `ThreadedCamera` producer-consumer mailbox."""

    diagnostics: CameraDiagnostics
    scene_mean_luminance: float
    unique_frames: int
    producer_captured_frames: int
    frames_dropped: int
    elapsed_s: float
    mean_fps: float
    read_latest_call_stats_ms: LatencyStats
    fresh_frame_wait_stats_ms: LatencyStats
    frame_age_stats_ms: LatencyStats
    simulated_load_stats_ms: LatencyStats
    dangling_threads: int


def simulate_inference_load_ms(target_ms: float) -> float:
    """Simulate GIL-releasing C++ inference work for `target_ms` milliseconds.

    Uses OS sleep for coarse intervals (>16.5 ms) to avoid busy-waiting, then
    yields via `time.sleep(0)` until the `perf_counter_ns` deadline so Windows'
    15.625 ms default timer tick does not overshoot 22 ms to 31.25 ms.

    Returns:
        Actual elapsed milliseconds measured by `time.perf_counter_ns()`.
    """
    if target_ms <= 0.0:
        return 0.0
    t_start_ns = time.perf_counter_ns()
    t_deadline_ns = t_start_ns + int(round(target_ms * 1_000_000.0))

    while True:
        remaining_ns = t_deadline_ns - time.perf_counter_ns()
        if remaining_ns <= 0:
            break
        if remaining_ns > 16_500_000:
            time.sleep(0.002)
        else:
            time.sleep(0.0)

    return (time.perf_counter_ns() - t_start_ns) * 1e-6


def run_single_threaded_benchmark(
    *,
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    flip_horizontal: bool = True,
    target_fps: float = 30.0,
    prefer_mjpg: bool = True,
    backend_preference: str = "auto",
    simulated_load_ms: float = 22.0,
    duration_s: float = 5.0,
    warmup_frames: int = 15,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    load_fn: Callable[[float], float] = simulate_inference_load_ms,
    target_platform: Optional[str] = None,
) -> SingleThreadBenchResult:
    """Benchmark synchronous single-threaded `VideoCapture` under simulated load."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}.")
    if warmup_frames < 0:
        raise ValueError(f"warmup_frames must be >= 0, got {warmup_frames}.")
    if simulated_load_ms < 0.0:
        raise ValueError(f"simulated_load_ms must be >= 0, got {simulated_load_ms}.")

    cap, diag = configure_and_open_capture(
        camera_index=camera_index,
        width=width,
        height=height,
        target_fps=target_fps,
        buffer_size=1,
        prefer_mjpg=prefer_mjpg,
        backend_preference=backend_preference,
        capture_factory=capture_factory,
        platform=target_platform,
    )

    scene_lum = 0.0
    wait_samples_ms: list[float] = []
    load_samples_ms: list[float] = []
    try:
        for i in range(warmup_frames):
            ok, raw_bgr = cap.read()
            if not ok or raw_bgr is None:
                raise RuntimeError("CAMERA_LOST: Warmup read failed in single-threaded benchmark.")
            validate_bgr_frame(raw_bgr)
            if i == warmup_frames - 1:
                scene_lum = float(np.mean(raw_bgr))

        t_bench_start_ns = time.perf_counter_ns()
        deadline_ns = t_bench_start_ns + int(round(duration_s * 1_000_000_000.0))

        while True:
            t_wait0 = time.perf_counter_ns()
            ok, raw_bgr = cap.read()
            if not ok or raw_bgr is None:
                raise RuntimeError("CAMERA_LOST: Camera disconnected during single-threaded benchmark.")
            validate_bgr_frame(raw_bgr)
            # Match ThreadedCamera's mirror + RGB conversion work fairly.
            bgr = cv2.flip(raw_bgr, 1) if flip_horizontal else raw_bgr.copy()
            _rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_wait1 = time.perf_counter_ns()

            if scene_lum == 0.0 and not wait_samples_ms:
                scene_lum = float(np.mean(bgr))

            wait_samples_ms.append((t_wait1 - t_wait0) * 1e-6)
            actual_load_ms = load_fn(simulated_load_ms)
            load_samples_ms.append(max(0.0, float(actual_load_ms)))

            if time.perf_counter_ns() >= deadline_ns:
                break

        elapsed_s = max(1e-9, (time.perf_counter_ns() - t_bench_start_ns) * 1e-9)
    finally:
        cap.release()

    unique_frames = len(wait_samples_ms)
    return SingleThreadBenchResult(
        diagnostics=diag,
        scene_mean_luminance=scene_lum,
        unique_frames=unique_frames,
        elapsed_s=elapsed_s,
        mean_fps=unique_frames / elapsed_s,
        consumer_wait_stats_ms=compute_latency_stats(wait_samples_ms),
        simulated_load_stats_ms=compute_latency_stats(load_samples_ms),
        frames_dropped=0,
    )


def run_threaded_camera_benchmark(
    *,
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    flip_horizontal: bool = True,
    target_fps: float = 30.0,
    prefer_mjpg: bool = True,
    backend_preference: str = "auto",
    simulated_load_ms: float = 22.0,
    duration_s: float = 5.0,
    warmup_frames: int = 15,
    poll_sleep_s: float = 0.0005,
    frame_timeout_s: float = 3.0,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    load_fn: Callable[[float], float] = simulate_inference_load_ms,
    monotonic_fn: Callable[[], float] = time.monotonic,
    target_platform: Optional[str] = None,
) -> ThreadedBenchResult:
    """Benchmark decoupled `ThreadedCamera` under simulated 22 ms consumer load."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}.")
    if warmup_frames < 0:
        raise ValueError(f"warmup_frames must be >= 0, got {warmup_frames}.")
    if simulated_load_ms < 0.0:
        raise ValueError(f"simulated_load_ms must be >= 0, got {simulated_load_ms}.")

    threads_before = threading.active_count()

    read_call_samples_ms: list[float] = []
    fresh_wait_samples_ms: list[float] = []
    frame_age_samples_ms: list[float] = []
    load_samples_ms: list[float] = []
    seen_ids: list[int] = []
    scene_lum = 0.0

    with ThreadedCamera(
        camera_index=camera_index,
        width=width,
        height=height,
        flip_horizontal=flip_horizontal,
        target_fps=target_fps,
        buffer_size=1,
        prefer_mjpg=prefer_mjpg,
        backend_preference=backend_preference,
        capture_factory=capture_factory,
        monotonic_fn=monotonic_fn,
        platform=target_platform,
    ) as cam:
        last_id = -1

        # Warm up distinct hardware frames before measurement window.
        for i in range(warmup_frames):
            t_wait_deadline = time.perf_counter() + frame_timeout_s
            while True:
                frame = cam.read_latest(last_seen_id=last_id)
                if frame is not None:
                    last_id = frame.frame_id
                    if i == warmup_frames - 1:
                        scene_lum = float(np.mean(frame.bgr))
                    break
                if cam.camera_lost:
                    raise RuntimeError("CAMERA_LOST: Camera lost during ThreadedCamera warmup.")
                rem = t_wait_deadline - time.perf_counter()
                if rem <= 0.0:
                    raise TimeoutError("Timed out waiting for warmup frame from ThreadedCamera.")
                cam.wait_for_next_frame(last_seen_id=last_id, timeout_s=min(0.05, rem))

        captured_before = cam.frames_captured
        dropped_before = cam.dropped_frames
        t_bench_start_ns = time.perf_counter_ns()
        deadline_ns = t_bench_start_ns + int(round(duration_s * 1_000_000_000.0))

        while True:
            t_fresh0_ns = time.perf_counter_ns()
            t_wait_deadline = time.perf_counter() + frame_timeout_s
            frame = None

            while True:
                t_call0_ns = time.perf_counter_ns()
                frame = cam.read_latest(last_seen_id=last_id)
                t_call1_ns = time.perf_counter_ns()
                read_call_samples_ms.append((t_call1_ns - t_call0_ns) * 1e-6)

                if frame is not None:
                    break
                if cam.camera_lost:
                    raise RuntimeError("CAMERA_LOST: Camera lost during ThreadedCamera benchmark.")
                rem = t_wait_deadline - time.perf_counter()
                if rem <= 0.0:
                    raise TimeoutError("Timed out waiting for fresh frame from ThreadedCamera.")
                cam.wait_for_next_frame(last_seen_id=last_id, timeout_s=min(0.05, rem))

            t_fresh1_ns = time.perf_counter_ns()
            now_mono = float(monotonic_fn())

            if frame.frame_id <= last_id:
                raise AssertionError(
                    f"Duplicate or out-of-order frame_id={frame.frame_id} <= {last_id}"
                )
            last_id = frame.frame_id
            seen_ids.append(frame.frame_id)

            if scene_lum == 0.0 and len(seen_ids) == 1:
                scene_lum = float(np.mean(frame.bgr))

            fresh_wait_samples_ms.append((t_fresh1_ns - t_fresh0_ns) * 1e-6)
            frame_age_samples_ms.append(max(0.0, (now_mono - frame.timestamp) * 1000.0))

            actual_load_ms = load_fn(simulated_load_ms)
            load_samples_ms.append(max(0.0, float(actual_load_ms)))

            if time.perf_counter_ns() >= deadline_ns:
                break

        elapsed_s = max(1e-9, (time.perf_counter_ns() - t_bench_start_ns) * 1e-9)
        captured_delta = max(0, cam.frames_captured - captured_before)
        dropped_delta = max(0, cam.dropped_frames - dropped_before)
        diag = cam.diagnostics

    threads_after = threading.active_count()
    dangling = max(0, threads_after - threads_before)

    if diag is None:
        raise RuntimeError("ThreadedCamera diagnostics missing after benchmark run.")

    unique_frames = len(seen_ids)
    return ThreadedBenchResult(
        diagnostics=diag,
        scene_mean_luminance=scene_lum,
        unique_frames=unique_frames,
        producer_captured_frames=captured_delta,
        frames_dropped=dropped_delta,
        elapsed_s=elapsed_s,
        mean_fps=unique_frames / elapsed_s,
        read_latest_call_stats_ms=compute_latency_stats(read_call_samples_ms),
        fresh_frame_wait_stats_ms=compute_latency_stats(fresh_wait_samples_ms),
        frame_age_stats_ms=compute_latency_stats(frame_age_samples_ms),
        simulated_load_stats_ms=compute_latency_stats(load_samples_ms),
        dangling_threads=dangling,
    )


def format_week3_comparison_report(
    single: SingleThreadBenchResult,
    threaded: ThreadedBenchResult,
    simulated_load_ms: float,
) -> str:
    """Format human- and thesis-readable Week 3 threading benchmark comparison."""
    diag = threaded.diagnostics
    w, h = diag.actual_resolution
    ret_mean = threaded.read_latest_call_stats_ms.mean_ms
    ret_p95 = threaded.read_latest_call_stats_ms.p95_ms
    fps_speedup = (
        ((threaded.mean_fps - single.mean_fps) / single.mean_fps) * 100.0
        if single.mean_fps > 1e-9
        else 0.0
    )

    lines = [
        "=" * 78,
        "ATLAS-Assist Week 3 Benchmark: Single-Threaded VideoCapture vs. ThreadedCamera",
        "=" * 78,
        f"Host Environment     : Python {platform.python_version()} on {platform.platform()}",
        f"Camera Backend       : {diag.backend_name} | Actual Res: {w}x{h} | FOURCC: {diag.reported_fourcc}",
        (
            f"Driver Props (OD12)  : requested_fps={diag.requested_fps:.1f}, "
            f"driver_reported_fps={diag.reported_fps:.1f}, "
            f"buf_set_ok={diag.buffer_size_set_accepted}, "
            f"driver_reported_buf={diag.reported_buffer_size:.1f}"
        ),
        (
            f"Scene Luminance      : mean_bgr={threaded.scene_mean_luminance:.1f}/255 "
            "(note: <55 often triggers UVC low-light auto-exposure 10-15 Hz throttling)"
        ),
        f"Simulated Inference  : target={simulated_load_ms:.1f} ms "
        f"(single actual mean={single.simulated_load_stats_ms.mean_ms:.2f} ms, "
        f"threaded actual mean={threaded.simulated_load_stats_ms.mean_ms:.2f} ms)",
        "-" * 78,
        "[1] Single-Threaded Synchronous VideoCapture",
        f"  unique_frames      : {single.unique_frames} over {single.elapsed_s:.2f}s",
        f"  mean_fps           : {single.mean_fps:.2f} FPS",
        (
            f"  consumer_wait_ms   : mean={single.consumer_wait_stats_ms.mean_ms:.3f}, "
            f"p95={single.consumer_wait_stats_ms.p95_ms:.3f}, "
            f"p99={single.consumer_wait_stats_ms.p99_ms:.3f} (blocking cap.read + RGB)"
        ),
        f"  frames_dropped     : {single.frames_dropped} (blocks main thread instead of dropping)",
        "-" * 78,
        "[2] Decoupled Multithreaded ThreadedCamera (Subsystem 1A)",
        (
            f"  unique_frames      : {threaded.unique_frames} consumed / "
            f"{threaded.producer_captured_frames} captured over {threaded.elapsed_s:.2f}s"
        ),
        f"  mean_fps           : {threaded.mean_fps:.2f} FPS ({fps_speedup:+.1f}% vs single-threaded)",
        (
            f"  read_latest_ms     : mean={ret_mean:.4f}, p95={ret_p95:.4f}, "
            f"p99={threaded.read_latest_call_stats_ms.p99_ms:.4f}, "
            f"max={threaded.read_latest_call_stats_ms.max_ms:.4f} "
            "(target < 0.2000 ms; smoke < 0.5000 ms)"
        ),
        (
            f"  fresh_arrival_wait : mean={threaded.fresh_frame_wait_stats_ms.mean_ms:.3f} ms, "
            f"p95={threaded.fresh_frame_wait_stats_ms.p95_ms:.3f} ms "
            "(time waiting for next hardware frame when consumer finishes early)"
        ),
        (
            f"  frame_age_ms       : mean={threaded.frame_age_stats_ms.mean_ms:.3f}, "
            f"p95={threaded.frame_age_stats_ms.p95_ms:.3f}, "
            f"p99={threaded.frame_age_stats_ms.p99_ms:.3f} (monotonic age at consumption)"
        ),
        f"  frames_dropped     : {threaded.frames_dropped} (stale mailbox frames skipped)",
        f"  dangling_threads   : {threaded.dangling_threads} (expected 0)",
        "-" * 78,
        "Gate Evaluation (OD01 / AC01):",
        f"  read_latest < 0.2 ms target : {'PASS' if ret_mean < 0.2 else 'FAIL'} (mean={ret_mean:.4f} ms, p95={ret_p95:.4f} ms)",
        f"  read_latest < 0.5 ms smoke  : {'PASS' if ret_mean < 0.5 else 'FAIL'}",
        f"  FPS >= 30.0 target          : {'PASS' if threaded.mean_fps >= 30.0 else 'HARDWARE-LIMITED / BELOW TARGET'} ({threaded.mean_fps:.2f} FPS)",
        f"  FPS >= 28.0 Phase-1 smoke   : {'PASS' if threaded.mean_fps >= 28.0 else 'HARDWARE-LIMITED / BELOW TARGET'} ({threaded.mean_fps:.2f} FPS)",
        f"  Clean shutdown (0 leaked)   : {'PASS' if threaded.dangling_threads == 0 else 'FAIL'}",
        "=" * 78,
    ]
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ATLAS-Assist Week 3: Compare single-threaded VideoCapture vs. "
            "ThreadedCamera under simulated 22 ms inference load."
        )
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT)
    parser.add_argument(
        "--backend",
        choices=("auto", "dshow", "msmf", "default"),
        default="auto",
        help="OpenCV capture backend preference (default: auto -> CAP_DSHOW then default).",
    )
    parser.add_argument(
        "--no-mjpg",
        action="store_true",
        help="Disable MJPG FOURCC negotiation (test default uncompressed driver format).",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=30.0,
        help="Requested camera capture FPS (default: 30.0).",
    )
    parser.add_argument(
        "--simulated-load-ms",
        type=float,
        default=22.0,
        help="Simulated consumer inference workload per frame in ms (default: 22.0).",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=5.0,
        help="Measurement duration per mode in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=15,
        help="Warmup frames discarded prior to measurement (default: 15).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    prefer_mjpg = not args.no_mjpg
    try:
        single_res = run_single_threaded_benchmark(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            target_fps=args.target_fps,
            prefer_mjpg=prefer_mjpg,
            backend_preference=args.backend,
            simulated_load_ms=args.simulated_load_ms,
            duration_s=args.duration_s,
            warmup_frames=args.warmup_frames,
        )
        threaded_res = run_threaded_camera_benchmark(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            target_fps=args.target_fps,
            prefer_mjpg=prefer_mjpg,
            backend_preference=args.backend,
            simulated_load_ms=args.simulated_load_ms,
            duration_s=args.duration_s,
            warmup_frames=args.warmup_frames,
        )
    except (RuntimeError, TimeoutError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(
        format_week3_comparison_report(
            single=single_res,
            threaded=threaded_res,
            simulated_load_ms=args.simulated_load_ms,
        )
    )
    return 0 if threaded_res.dangling_threads == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
