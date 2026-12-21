"""Week 10 Interactive Tuner & Benchmark: One Euro (1€) Filter vs. Static EMA.

1. Interactive OpenCV trackbar tuner (`min_cutoff` 0.1-5.0 Hz, `beta` 0.00-0.20)
   displaying raw RED landmarks vs. 1€-filtered GREEN landmarks in real time.
2. Offline Matplotlib comparison against Week 9's static EMA CSV trace
   (`benchmarks/week9_l8_trajectory.csv`) or a synthetic fallback trajectory,
   saved to `benchmarks/week10_one_euro_vs_ema.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_assist.filtering.one_euro_filter import OneEuroFilterND  # noqa: E402
from atlas_assist.sensing.landmark_extractor import HAND_CONNECTIONS  # noqa: E402
from benchmarks.week9_tremor_ema import (  # noqa: E402
    DEFAULT_CSV_PATH,
    DEFAULT_STILL_DURATION_S,
    EMABenchmarkMetrics,
    compute_phase_lag_ms,
    compute_stationary_rmse,
    ema_filter,
    generate_synthetic_trajectory,
    inject_tremor,
    load_l8_trajectory,
)

DEFAULT_PNG_PATH: Path = _REPO_ROOT / "benchmarks" / "week10_one_euro_vs_ema.png"
WINDOW_NAME: str = "Week 10: One Euro (1€) Filter Tuner (q/ESC to finish)"


def _draw_skeleton(
    frame_bgr: np.ndarray,
    coords_norm: np.ndarray,
    color: tuple[int, int, int],
    radius: int = 3,
    thickness: int = 1,
) -> None:
    """Draw 21-point hand skeleton in the specified BGR color."""
    h, w = frame_bgr.shape[:2]
    pts = [
        (int(round(float(coords_norm[i, 0]) * w)), int(round(float(coords_norm[i, 1]) * h)))
        for i in range(coords_norm.shape[0])
    ]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], color, thickness, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame_bgr, pt, radius, color, -1, cv2.LINE_AA)


def run_interactive_tuner(
    *,
    camera_index: int = 0,
    initial_min_cutoff: float = 1.0,
    initial_beta: float = 0.05,
    d_cutoff: float = 1.0,
) -> tuple[float, float]:
    """Launch live OpenCV trackbar tuner comparing raw (red) vs 1€-filtered (green) landmarks.

    Returns:
        Final ``(min_cutoff, beta)`` values selected by the user.
    """
    from atlas_assist.sensing.landmark_extractor import LandmarkExtractor
    from atlas_assist.sensing.threaded_camera import ThreadedCamera

    flt = OneEuroFilterND(
        min_cutoff=initial_min_cutoff,
        beta=initial_beta,
        d_cutoff=d_cutoff,
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    # min_cutoff: 0.1..5.0 Hz -> trackbar 1..50 (scale /10)
    cv2.createTrackbar(
        "min_cutoff (x0.1 Hz)",
        WINDOW_NAME,
        int(round(np.clip(initial_min_cutoff, 0.1, 5.0) * 10)),
        50,
        lambda _v: None,
    )
    cv2.setTrackbarMin("min_cutoff (x0.1 Hz)", WINDOW_NAME, 1)

    # beta: 0.000..0.200 -> trackbar 0..200 (scale /1000)
    cv2.createTrackbar(
        "beta (x0.001)",
        WINDOW_NAME,
        int(round(np.clip(initial_beta, 0.0, 0.20) * 1000)),
        200,
        lambda _v: None,
    )

    last_seen_id = -1
    t_prev_fps = time.perf_counter()
    fps_ema = 0.0

    print("[Week 10] Interactive 1€ Tuner started. Adjust trackbars; press 'q' or ESC to exit & plot.")
    with ThreadedCamera(camera_index=camera_index) as camera:
        with LandmarkExtractor(num_hands=1) as extractor:
            while True:
                if not camera.wait_for_next_frame(last_seen_id=last_seen_id, timeout_s=0.1):
                    continue
                frame = camera.read_latest(last_seen_id=last_seen_id)
                if frame is None:
                    continue
                last_seen_id = frame.frame_id

                # Read live trackbar values
                mc_pos = max(1, cv2.getTrackbarPos("min_cutoff (x0.1 Hz)", WINDOW_NAME))
                beta_pos = max(0, cv2.getTrackbarPos("beta (x0.001)", WINDOW_NAME))
                flt.min_cutoff = mc_pos / 10.0
                flt.beta = beta_pos / 1000.0

                landmarks = extractor.process(frame)
                vis = frame.bgr.copy()

                if landmarks.detected and landmarks.coords_norm is not None:
                    raw_coords = landmarks.coords_norm
                    filtered_coords = flt.filter(raw_coords, landmarks.timestamp)
                    _draw_skeleton(vis, raw_coords, color=(0, 0, 255), radius=3, thickness=1)
                    _draw_skeleton(vis, filtered_coords, color=(0, 255, 0), radius=4, thickness=2)
                else:
                    # Reset filter on tracking loss to prevent velocity spikes on re-entry
                    flt.reset()

                now = time.perf_counter()
                dt = max(now - t_prev_fps, 1e-6)
                t_prev_fps = now
                fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * (1.0 / dt))

                cv2.putText(
                    vis,
                    f"1E Filter | min_cutoff={flt.min_cutoff:.1f} Hz | beta={flt.beta:.3f} | {fps_ema:.1f} FPS",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    "RED: Raw MediaPipe | GREEN: 1€ Filtered",
                    (12, 54),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

    cv2.destroyAllWindows()
    return flt.min_cutoff, flt.beta


def run_comparison_against_ema(
    timestamps: np.ndarray,
    clean_coords: np.ndarray,
    *,
    min_cutoff: float = 1.0,
    beta: float = 0.05,
    d_cutoff: float = 1.0,
    still_duration_s: float = DEFAULT_STILL_DURATION_S,
    freq_hz: float = 5.0,
    amplitude: float = 0.015,
    output_png: Path = DEFAULT_PNG_PATH,
) -> list[EMABenchmarkMetrics]:
    """Compare OneEuroFilterND against Static EMA (alpha=0.1, 0.7) on Week 9 trace."""
    t_rel = np.asarray(timestamps, dtype=np.float64) - timestamps[0]
    noisy_coords = inject_tremor(
        clean_coords,
        t_rel,
        freq_hz=freq_hz,
        amplitude=amplitude,
    )

    ref_x = clean_coords[:, 0]
    raw_x = noisy_coords[:, 0]
    stationary_mask = t_rel <= still_duration_s
    sweep_mask = t_rel > still_duration_s
    if not np.any(stationary_mask) or not np.any(sweep_mask):
        mid = t_rel.size // 2
        stationary_mask = np.zeros_like(t_rel, dtype=bool)
        stationary_mask[:mid] = True
        sweep_mask = ~stationary_mask

    ema_01 = ema_filter(raw_x, 0.1)
    ema_07 = ema_filter(raw_x, 0.7)

    # Run vectorized OneEuroFilterND over (N, 3) landmarks (here 1x3 per step or full 21x3)
    flt = OneEuroFilterND(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    one_euro_coords = np.empty_like(noisy_coords, dtype=np.float32)
    for i in range(noisy_coords.shape[0]):
        one_euro_coords[i] = flt.filter(noisy_coords[i].astype(np.float32), float(t_rel[i]))
    one_euro_x = one_euro_coords[:, 0].astype(np.float64)

    candidates = [
        ("Raw + Tremor", None, raw_x),
        ("EMA (alpha=0.1)", 0.1, ema_01),
        ("EMA (alpha=0.7)", 0.7, ema_07),
        (f"1€ (fc={min_cutoff:.1f}, b={beta:.3f})", None, one_euro_x),
    ]

    metrics: list[EMABenchmarkMetrics] = []
    for label, alpha, sig in candidates:
        metrics.append(
            EMABenchmarkMetrics(
                label=label,
                alpha=alpha,
                stationary_rmse=compute_stationary_rmse(sig, ref_x, stationary_mask),
                phase_lag_ms=compute_phase_lag_ms(sig, ref_x, t_rel, sweep_mask),
            )
        )

    _plot_comparison(
        t_rel=t_rel,
        raw_x=raw_x,
        ema_01=ema_01,
        ema_07=ema_07,
        one_euro_x=one_euro_x,
        stationary_mask=stationary_mask,
        sweep_mask=sweep_mask,
        metrics=metrics,
        output_png=output_png,
    )
    return metrics


def _plot_comparison(
    *,
    t_rel: np.ndarray,
    raw_x: np.ndarray,
    ema_01: np.ndarray,
    ema_07: np.ndarray,
    one_euro_x: np.ndarray,
    stationary_mask: np.ndarray,
    sweep_mask: np.ndarray,
    metrics: list[EMABenchmarkMetrics],
    output_png: Path,
) -> None:
    """Save 2-panel Matplotlib comparison of 1€ Filter vs. Static EMA."""
    m_raw, m_01, m_07, m_1e = metrics

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), dpi=140)
    fig.suptitle(
        "Week 10: Vectorized One Euro (1€) Filter vs. Static EMA Benchmark",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Stationary Hold
    t_stat = t_rel[stationary_mask]
    ax1.plot(t_stat, raw_x[stationary_mask], color="#9aa0a6", alpha=0.65, lw=1.0, label="Raw + Tremor")
    ax1.plot(t_stat, ema_07[stationary_mask], color="#e37400", alpha=0.85, lw=1.2, label="EMA (alpha=0.7)")
    ax1.plot(t_stat, ema_01[stationary_mask], color="#1a73e8", alpha=0.85, lw=1.5, label="EMA (alpha=0.1)")
    ax1.plot(t_stat, one_euro_x[stationary_mask], color="#188038", lw=1.9, label=m_1e.label)
    ax1.set_title("Panel 1: Stationary Hold — Tremor & Jitter Attenuation", fontsize=11)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Normalized L_8 X")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.text(
        0.015,
        0.06,
        (
            f"Stationary RMSE (jitter):\n"
            f"  Raw+Tremor : {m_raw.stationary_rmse:.5f}\n"
            f"  EMA a=0.7  : {m_07.stationary_rmse:.5f}\n"
            f"  EMA a=0.1  : {m_01.stationary_rmse:.5f}\n"
            f"  1€ Filter  : {m_1e.stationary_rmse:.5f}"
        ),
        transform=ax1.transAxes,
        fontsize=8.5,
        family="monospace",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#dadce0"},
    )

    # Panel 2: Rapid Left-Right Sweep (4s zoom)
    t_sw = t_rel[sweep_mask]
    zoom_end = min(float(t_sw[0]) + 4.0, float(t_sw[-1]))
    zoom_mask = sweep_mask & (t_rel <= zoom_end)
    t_zoom = t_rel[zoom_mask]

    ax2.plot(t_zoom, raw_x[zoom_mask], color="#9aa0a6", alpha=0.65, lw=1.0, label="Raw + Tremor")
    ax2.plot(t_zoom, ema_07[zoom_mask], color="#e37400", alpha=0.85, lw=1.3, label="EMA (alpha=0.7)")
    ax2.plot(t_zoom, ema_01[zoom_mask], color="#1a73e8", alpha=0.85, lw=1.5, label="EMA (alpha=0.1)")
    ax2.plot(t_zoom, one_euro_x[zoom_mask], color="#188038", lw=2.0, label=m_1e.label)
    ax2.set_title("Panel 2: Rapid Left–Right Sweep — Adaptive Phase Lag", fontsize=11)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Normalized L_8 X")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.text(
        0.015,
        0.06,
        (
            f"Step-Response Phase Lag:\n"
            f"  EMA a=0.7  : {m_07.phase_lag_ms:5.1f} ms\n"
            f"  EMA a=0.1  : {m_01.phase_lag_ms:5.1f} ms\n"
            f"  1€ Filter  : {m_1e.phase_lag_ms:5.1f} ms"
        ),
        transform=ax2.transAxes,
        fontsize=8.5,
        family="monospace",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#dadce0"},
    )

    fig.tight_layout(rect=[0, 0.0, 1, 0.95])
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)
    print(f"[Week 10] Saved 1€ vs. Static EMA comparison figure to {output_png}")


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 10: Interactive One Euro (1€) Filter Tuner & EMA Comparison"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Week 9 L_8 trajectory CSV path for Matplotlib comparison.",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip live OpenCV trackbar tuner and run only the Matplotlib comparison.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic 20s trajectory if Week 9 CSV does not exist.",
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--min-cutoff", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--d-cutoff", type=float, default=1.0)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_PNG_PATH)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    min_cutoff = args.min_cutoff
    beta = args.beta

    if not args.compare_only:
        min_cutoff, beta = run_interactive_tuner(
            camera_index=args.camera_index,
            initial_min_cutoff=min_cutoff,
            initial_beta=beta,
            d_cutoff=args.d_cutoff,
        )

    if args.csv.is_file() and not args.synthetic:
        timestamps, clean_coords = load_l8_trajectory(args.csv)
    else:
        if not args.synthetic:
            print(f"[Week 10] CSV '{args.csv}' not found; using synthetic 20s trajectory.")
        timestamps, clean_coords = generate_synthetic_trajectory()

    metrics = run_comparison_against_ema(
        timestamps,
        clean_coords,
        min_cutoff=min_cutoff,
        beta=beta,
        d_cutoff=args.d_cutoff,
        output_png=args.output_png,
    )

    print("\n=== Week 10: One Euro (1€) Filter vs. Static EMA ===")
    for m in metrics:
        print(
            f"  {m.label:28s} | Stationary RMSE: {m.stationary_rmse:.5f} | "
            f"Phase Lag: {m.phase_lag_ms:5.1f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
