"""Phase 1 Integration & Verification Gate (`ThreadedCamera` + `TelemetryHUD`).

Runs `ThreadedCamera` -> `TelemetryHUD.draw()` continuously for 10 seconds and
verifies the Phase 1 exit gates (`CV101_PROMPT_PACKS.md`, `IMPLEMENTATION_ROADMAP.md`,
`OD01`, `SEN-T04`, `SEN-T05`, `SEN-T08`, `PERF-T01`, `PERF-T03`, `PERF-T04`):
1. Average unique processed FPS >= 28.0 FPS (Phase 1 smoke; also reports >= 30.0 FPS target).
2. Consumer `read_latest()` latency < 0.500 ms (smoke) and < 0.200 ms (target).
3. Zero duplicate `frame_id` values processed (`R16`).
4. Clean shutdown with zero dangling threads (`threading.active_count() == 1` standalone).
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_assist.sensing.frame_inspector import (  # noqa: E402
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
)
from atlas_assist.sensing.threaded_camera import (  # noqa: E402
    CameraDiagnostics,
    ThreadedCamera,
)
from atlas_assist.ui.telemetry_hud import (  # noqa: E402
    LatencyStats,
    TelemetryHUD,
    compute_latency_stats,
)

DEFAULT_PHASE1_DURATION_S: float = 10.0
SMOKE_MIN_FPS: float = 28.0
TARGET_MIN_FPS: float = 30.0
SMOKE_MAX_READ_MS: float = 0.5
TARGET_MAX_READ_MS: float = 0.2


@dataclass(frozen=True)
class Phase1VerificationResult:
    """Structured outcome of the 10-second Phase 1 integration gate."""

    diagnostics: CameraDiagnostics
    duration_s: float
    unique_frames_processed: int
    producer_frames_captured: int
    frames_dropped: int
    duplicate_frame_ids: int
    average_fps: float
    producer_fps: float
    read_latest_stats_ms: LatencyStats
    hud_draw_stats_ms: LatencyStats
    frame_age_stats_ms: LatencyStats
    threads_before: int
    threads_after: int
    dangling_threads: int
    fps_smoke_passed: bool
    fps_target_passed: bool
    read_smoke_passed: bool
    read_target_passed: bool
    no_duplicates_passed: bool
    clean_shutdown_passed: bool
    standalone_single_thread_after: bool
    overall_smoke_passed: bool


def run_phase1_verification(
    *,
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    backend_preference: str = "auto",
    duration_s: float = DEFAULT_PHASE1_DURATION_S,
    warmup_frames: int = 10,
    min_fps_smoke: float = SMOKE_MIN_FPS,
    show_preview: bool = False,
    frame_timeout_s: float = 3.0,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    monotonic_fn: Callable[[], float] = time.monotonic,
    target_platform: Optional[str] = None,
) -> Phase1VerificationResult:
    """Execute `ThreadedCamera` + `TelemetryHUD` integration check over `duration_s`."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}.")
    if warmup_frames < 0:
        raise ValueError(f"warmup_frames must be >= 0, got {warmup_frames}.")

    threads_before = threading.active_count()
    hud = TelemetryHUD(alpha=0.1, history_size=5_000)

    read_latencies_ms: list[float] = []
    frame_ages_ms: list[float] = []
    seen_ids: set[int] = set()
    duplicate_count = 0
    window_created = False
    window_name = "ATLAS-Assist Phase 1 Verification [DRY-RUN]"

    try:
        with ThreadedCamera(
            camera_index=camera_index,
            width=width,
            height=height,
            backend_preference=backend_preference,
            capture_factory=capture_factory,
            monotonic_fn=monotonic_fn,
            platform=target_platform,
        ) as cam:
            last_id = -1

            for _ in range(warmup_frames):
                t_deadline = time.perf_counter() + frame_timeout_s
                while True:
                    frame = cam.read_latest(last_seen_id=last_id)
                    if frame is not None:
                        last_id = frame.frame_id
                        _ = hud.draw(frame.bgr, extra_status="WARMUP")
                        break
                    if cam.camera_lost:
                        raise RuntimeError("CAMERA_LOST: Camera lost during Phase 1 warmup.")
                    rem = t_deadline - time.perf_counter()
                    if rem <= 0.0:
                        raise TimeoutError("Timed out waiting for warmup frame in Phase 1 verification.")
                    cam.wait_for_next_frame(last_seen_id=last_id, timeout_s=min(0.05, rem))

            hud.reset()
            captured_before = cam.frames_captured
            dropped_before = cam.dropped_frames

            t_start_ns = time.perf_counter_ns()
            t_end_deadline_ns = t_start_ns + int(round(duration_s * 1_000_000_000.0))

            while time.perf_counter_ns() < t_end_deadline_ns:
                t_call0 = time.perf_counter_ns()
                frame = cam.read_latest(last_seen_id=last_id)
                t_call1 = time.perf_counter_ns()
                read_latencies_ms.append((t_call1 - t_call0) * 1e-6)

                if frame is None:
                    if cam.camera_lost:
                        raise RuntimeError("CAMERA_LOST: Camera disconnected during Phase 1 verification.")
                    rem_s = max(0.0, (t_end_deadline_ns - time.perf_counter_ns()) * 1e-9)
                    if rem_s <= 0.0:
                        break
                    cam.wait_for_next_frame(last_seen_id=last_id, timeout_s=min(0.05, rem_s))
                    continue

                if frame.frame_id in seen_ids or frame.frame_id <= last_id:
                    duplicate_count += 1
                seen_ids.add(frame.frame_id)
                last_id = frame.frame_id

                now_mono = float(monotonic_fn())
                frame_ages_ms.append(max(0.0, (now_mono - frame.timestamp) * 1000.0))

                annotated = hud.draw(
                    frame.bgr,
                    extra_status=f"PHASE1 VERIFY | frame_id={frame.frame_id}",
                )
                if show_preview:
                    cv2.imshow(window_name, annotated)
                    window_created = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break

            elapsed_s = max(1e-9, (time.perf_counter_ns() - t_start_ns) * 1e-9)
            captured_delta = max(0, cam.frames_captured - captured_before)
            dropped_delta = max(0, cam.dropped_frames - dropped_before)
            diag = cam.diagnostics
    finally:
        if window_created:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    threads_after = threading.active_count()
    dangling = max(0, threads_after - threads_before)

    if diag is None:
        raise RuntimeError("CameraDiagnostics missing after Phase 1 run.")
    if not seen_ids:
        raise RuntimeError("Zero distinct frames processed during Phase 1 verification.")

    unique_count = len(seen_ids)
    avg_fps = unique_count / elapsed_s
    prod_fps = captured_delta / elapsed_s

    read_stats = compute_latency_stats(read_latencies_ms)
    draw_stats = hud.get_draw_overhead_stats()
    if draw_stats is None:
        raise RuntimeError("HUD draw statistics missing after Phase 1 verification.")
    age_stats = compute_latency_stats(frame_ages_ms)

    fps_smoke_ok = avg_fps >= min_fps_smoke
    fps_target_ok = avg_fps >= TARGET_MIN_FPS
    read_smoke_ok = read_stats.mean_ms < SMOKE_MAX_READ_MS
    read_target_ok = read_stats.mean_ms < TARGET_MAX_READ_MS
    no_dup_ok = duplicate_count == 0
    clean_stop_ok = dangling == 0

    return Phase1VerificationResult(
        diagnostics=diag,
        duration_s=elapsed_s,
        unique_frames_processed=unique_count,
        producer_frames_captured=captured_delta,
        frames_dropped=dropped_delta,
        duplicate_frame_ids=duplicate_count,
        average_fps=avg_fps,
        producer_fps=prod_fps,
        read_latest_stats_ms=read_stats,
        hud_draw_stats_ms=draw_stats,
        frame_age_stats_ms=age_stats,
        threads_before=threads_before,
        threads_after=threads_after,
        dangling_threads=dangling,
        fps_smoke_passed=fps_smoke_ok,
        fps_target_passed=fps_target_ok,
        read_smoke_passed=read_smoke_ok,
        read_target_passed=read_target_ok,
        no_duplicates_passed=no_dup_ok,
        clean_shutdown_passed=clean_stop_ok,
        standalone_single_thread_after=(threads_after == 1),
        overall_smoke_passed=(
            fps_smoke_ok and read_smoke_ok and no_dup_ok and clean_stop_ok
        ),
    )


def format_phase1_report(res: Phase1VerificationResult) -> str:
    """Format Phase 1 verification summary showing both smoke and target gates."""
    w, h = res.diagnostics.actual_resolution
    r = res.read_latest_stats_ms
    d = res.hud_draw_stats_ms
    a = res.frame_age_stats_ms
    lines = [
        "=" * 78,
        "ATLAS-Assist Phase 1 Integration Verification (ThreadedCamera + TelemetryHUD)",
        "=" * 78,
        f"Host Environment         : Python {platform.python_version()} on {platform.platform()}",
        f"Camera Backend           : {res.diagnostics.backend_name} | Res: {w}x{h} | FOURCC: {res.diagnostics.reported_fourcc}",
        f"Run Duration             : {res.duration_s:.2f} s",
        f"Distinct Frames Consumed : {res.unique_frames_processed} (producer captured: {res.producer_frames_captured}, dropped: {res.frames_dropped})",
        f"Average Processed FPS    : {res.average_fps:.2f} FPS (producer hardware rate: {res.producer_fps:.2f} FPS)",
        f"read_latest() Latency    : mean={r.mean_ms:.4f} ms, p95={r.p95_ms:.4f} ms, p99={r.p99_ms:.4f} ms, max={r.max_ms:.4f} ms",
        f"TelemetryHUD.draw() Cost : mean={d.mean_ms:.3f} ms, p95={d.p95_ms:.3f} ms, p99={d.p99_ms:.3f} ms",
        f"Frame Age at Consumption : mean={a.mean_ms:.3f} ms, p95={a.p95_ms:.3f} ms, p99={a.p99_ms:.3f} ms",
        f"Duplicate frame_ids      : {res.duplicate_frame_ids}",
        f"Active Threads (pre/post): {res.threads_before} -> {res.threads_after} (dangling={res.dangling_threads})",
        "-" * 78,
        "Phase 1 Exit Gates:",
        f"  [1] Average FPS >= 28.0 smoke  : {'PASS' if res.fps_smoke_passed else 'FAIL / HARDWARE-LIMITED'} ({res.average_fps:.2f} FPS; 30.0 target: {'PASS' if res.fps_target_passed else 'BELOW 30.0'})",
        f"  [2] read_latest() < 0.5 ms     : {'PASS' if res.read_smoke_passed else 'FAIL'} (mean={r.mean_ms:.4f} ms; <0.2 ms target: {'PASS' if res.read_target_passed else 'FAIL'})",
        f"  [3] Zero duplicate frame_ids   : {'PASS' if res.no_duplicates_passed else 'FAIL'} ({res.duplicate_frame_ids})",
        f"  [4] Zero dangling threads      : {'PASS' if res.clean_shutdown_passed else 'FAIL'} (active_count() == {res.threads_after})",
        f"  OVERALL PHASE 1 GATE           : {'PASS' if res.overall_smoke_passed else 'FAIL (see hardware/gate metrics above)'}",
        "=" * 78,
    ]
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ATLAS-Assist Phase 1 Integration Verifier (ThreadedCamera + TelemetryHUD)."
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
        "--duration-s",
        type=float,
        default=DEFAULT_PHASE1_DURATION_S,
        help=f"Integration test duration in seconds (default: {DEFAULT_PHASE1_DURATION_S}).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show live OpenCV preview window during verification.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        result = run_phase1_verification(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            backend_preference=args.backend,
            duration_s=args.duration_s,
            show_preview=args.preview,
        )
    except (RuntimeError, TimeoutError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(format_phase1_report(result))
    if not result.standalone_single_thread_after:
        print(
            f"[ERROR] Expected threading.active_count() == 1 after stop(), got {result.threads_after}."
        )
        return 1
    return 0 if result.overall_smoke_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
