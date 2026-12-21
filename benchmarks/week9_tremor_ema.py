"""Week 9 Benchmark: Trajectory Recorder, Tremor Simulator & Static EMA Tradeoff.

Records a 20-second live CSV trace of raw index-fingertip coordinates L_8
(timestamp, x, y, z) from ThreadedCamera + LandmarkExtractor (10s stationary hold
followed by 10s rapid left-right sweep), injects synthetic 4-6 Hz Parkinsonian
tremor + Gaussian jitter, evaluates static first-order EMA filters
(alpha = 0.1, 0.3, 0.7), and saves a 2-panel tradeoff plot to:
    benchmarks/week9_static_ema_tradeoff.png
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Ensure repository root is importable when executed as `python benchmarks/week9_tremor_ema.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_assist.sensing.landmark_extractor import (  # noqa: E402
    LandmarkExtractor,
    draw_landmarks_overlay,
)
from atlas_assist.sensing.threaded_camera import ThreadedCamera  # noqa: E402

INDEX_TIP_IDX: int = 8
DEFAULT_DURATION_S: float = 20.0
DEFAULT_STILL_DURATION_S: float = 10.0
DEFAULT_CSV_PATH: Path = _REPO_ROOT / "benchmarks" / "week9_l8_trajectory.csv"
DEFAULT_PNG_PATH: Path = _REPO_ROOT / "benchmarks" / "week9_static_ema_tradeoff.png"
EMA_ALPHAS: tuple[float, ...] = (0.1, 0.3, 0.7)


@dataclass(frozen=True)
class EMABenchmarkMetrics:
    """Quantitative stationary jitter and dynamic lag metrics for one signal."""

    label: str
    alpha: Optional[float]
    stationary_rmse: float
    phase_lag_ms: float


def record_l8_trajectory(
    csv_path: Path = DEFAULT_CSV_PATH,
    *,
    duration_s: float = DEFAULT_DURATION_S,
    still_duration_s: float = DEFAULT_STILL_DURATION_S,
    camera_index: int = 0,
    show_preview: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Record live L_8 (timestamp, x, y, z) trajectory from ThreadedCamera + LandmarkExtractor.

    Args:
        csv_path: Destination CSV path.
        duration_s: Total recording duration in seconds (default 20.0).
        still_duration_s: Initial stationary hold phase in seconds (default 10.0).
        camera_index: Webcam index passed to ThreadedCamera.
        show_preview: Whether to display an OpenCV guidance window.

    Returns:
        Tuple ``(timestamps, coords)`` where ``timestamps`` has shape ``(N,)``
        (monotonic seconds) and ``coords`` has shape ``(N, 3)`` for ``(x, y, z)``.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    timestamps: list[float] = []
    coords: list[list[float]] = []

    print(
        f"[Week 9] Starting {duration_s:.0f}s L_8 trajectory recording -> {csv_path}\n"
        f"  Phase 1 (0-{still_duration_s:.0f}s): HOLD HAND STILL\n"
        f"  Phase 2 ({still_duration_s:.0f}-{duration_s:.0f}s): SWEEP RAPIDLY LEFT-RIGHT"
    )

    last_seen_id = -1
    with ThreadedCamera(camera_index=camera_index) as camera:
        with LandmarkExtractor(num_hands=1) as extractor:
            t_start = time.monotonic()
            while True:
                now = time.monotonic()
                elapsed = now - t_start
                if elapsed >= duration_s:
                    break

                if not camera.wait_for_next_frame(last_seen_id=last_seen_id, timeout_s=0.1):
                    continue
                frame = camera.read_latest(last_seen_id=last_seen_id)
                if frame is None:
                    continue
                last_seen_id = frame.frame_id

                landmarks = extractor.process(frame)
                if landmarks.detected and landmarks.coords_norm is not None:
                    l8 = landmarks.coords_norm[INDEX_TIP_IDX]
                    timestamps.append(float(landmarks.timestamp))
                    coords.append([float(l8[0]), float(l8[1]), float(l8[2])])

                if show_preview:
                    vis = frame.bgr.copy()
                    draw_landmarks_overlay(vis, landmarks)
                    in_still_phase = elapsed < still_duration_s
                    phase_text = (
                        f"HOLD STILL ({still_duration_s - elapsed:4.1f}s)"
                        if in_still_phase
                        else f"SWEEP LEFT-RIGHT ({duration_s - elapsed:4.1f}s)"
                    )
                    color = (0, 220, 0) if in_still_phase else (0, 165, 255)
                    cv2.putText(
                        vis,
                        phase_text,
                        (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        vis,
                        f"Samples: {len(timestamps)} | L_8 {'OK' if landmarks.detected else 'MISSING'}",
                        (16, 68),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (240, 240, 240),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Week 9: L_8 Trajectory Recorder (q/ESC to abort)", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        print("[Week 9] Recording aborted early by user.")
                        break

    if show_preview:
        cv2.destroyAllWindows()

    if not timestamps:
        raise RuntimeError(
            "No L_8 hand landmarks were recorded. Ensure your hand is visible to the camera."
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "x", "y", "z"])
        for ts, (x, y, z) in zip(timestamps, coords):
            writer.writerow([f"{ts:.6f}", f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])

    print(f"[Week 9] Saved {len(timestamps)} L_8 samples to {csv_path}")
    return np.asarray(timestamps, dtype=np.float64), np.asarray(coords, dtype=np.float64)


def load_l8_trajectory(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load recorded ``(timestamp, x, y, z)`` CSV trace."""
    timestamps: list[float] = []
    coords: list[list[float]] = []
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(float(row["timestamp"]))
            coords.append([float(row["x"]), float(row["y"]), float(row["z"])])
    if not timestamps:
        raise ValueError(f"CSV file '{csv_path}' contains no trajectory rows.")
    return np.asarray(timestamps, dtype=np.float64), np.asarray(coords, dtype=np.float64)


def generate_synthetic_trajectory(
    *,
    duration_s: float = DEFAULT_DURATION_S,
    still_duration_s: float = DEFAULT_STILL_DURATION_S,
    fps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean 20s synthetic L_8 trajectory (10s hold + 10s rapid sweep)."""
    num_samples = int(round(duration_s * fps))
    timestamps = np.linspace(0.0, duration_s, num_samples, endpoint=False, dtype=np.float64)
    coords = np.zeros((num_samples, 3), dtype=np.float64)

    # Stationary baseline at center of frame (x=0.5, y=0.5, z=0.0)
    coords[:, 0] = 0.5
    coords[:, 1] = 0.5
    coords[:, 2] = 0.0

    # Rapid left-right sweep in second half (1.2 Hz sinusoidal sweep, +/- 0.25 norm units)
    sweep_mask = timestamps >= still_duration_s
    t_sweep = timestamps[sweep_mask] - still_duration_s
    coords[sweep_mask, 0] = 0.5 + 0.25 * np.sin(2.0 * np.pi * 1.2 * t_sweep)
    coords[sweep_mask, 1] = 0.5 + 0.03 * np.cos(2.0 * np.pi * 0.6 * t_sweep)
    return timestamps, coords


def inject_tremor(
    coords: np.ndarray,
    timestamps: np.ndarray,
    freq_hz: float = 5.0,
    amplitude: float = 0.015,
    *,
    jitter_std: float = 0.0025,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Overlay realistic 4-6 Hz Parkinsonian sinusoidal tremor + Gaussian jitter.

    Args:
        coords: Clean trajectory array of shape ``(N,)`` or ``(N, D)``.
        timestamps: Monotonic sample timestamps of shape ``(N,)`` in seconds.
        freq_hz: Primary Parkinsonian tremor frequency in Hz (typically 4.0-6.0 Hz).
        amplitude: Peak sinusoidal tremor amplitude in normalized coordinate units.
        jitter_std: Standard deviation of additive Gaussian sensor/motor jitter.
        seed: Optional random seed for reproducible benchmarking.

    Returns:
        Tremor-corrupted copy of ``coords`` with identical shape.
    """
    coords_arr = np.asarray(coords, dtype=np.float64)
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    if coords_arr.shape[0] != ts_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: coords has {coords_arr.shape[0]} rows, "
            f"timestamps has {ts_arr.shape[0]} entries."
        )
    if ts_arr.size == 0:
        return coords_arr.copy()

    t = ts_arr - ts_arr[0]
    rng = np.random.default_rng(seed)

    # Slight frequency modulation within the 4-6 Hz band + harmonic for realism
    secondary_freq = float(np.clip(freq_hz + 0.6, 4.0, 6.0))
    primary_wave = np.sin(2.0 * np.pi * freq_hz * t)
    secondary_wave = 0.25 * np.sin(2.0 * np.pi * secondary_freq * t + 0.7)
    tremor_1d = amplitude * (0.8 * primary_wave + secondary_wave)

    if coords_arr.ndim == 1:
        jitter = rng.normal(0.0, jitter_std, size=coords_arr.shape)
        return coords_arr + tremor_1d + jitter

    noisy = coords_arr.copy()
    num_dims = coords_arr.shape[1]
    # Apply primary tremor across x (and phase-shifted on y, attenuated on z)
    phase_offsets = [0.0, np.pi / 3.0, np.pi / 2.0]
    dim_scales = [1.0, 0.75, 0.35]
    for dim in range(num_dims):
        phase = phase_offsets[dim] if dim < len(phase_offsets) else 0.0
        scale = dim_scales[dim] if dim < len(dim_scales) else 0.5
        wave = (
            0.8 * np.sin(2.0 * np.pi * freq_hz * t + phase)
            + 0.25 * np.sin(2.0 * np.pi * secondary_freq * t + phase + 0.7)
        )
        noisy[:, dim] += (amplitude * scale) * wave

    noisy += rng.normal(0.0, jitter_std, size=coords_arr.shape)
    return noisy


def ema_filter(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Apply static first-order Exponential Moving Average (EMA) filter.

    ``y[k] = alpha * x[k] + (1 - alpha) * y[k - 1]`` with ``y[0] = x[0]``.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha}")
    x = np.asarray(signal, dtype=np.float64)
    if x.size == 0:
        return x.copy()

    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    one_minus_alpha = 1.0 - alpha
    for k in range(1, x.shape[0]):
        y[k] = alpha * x[k] + one_minus_alpha * y[k - 1]
    return y


def compute_stationary_rmse(
    candidate: np.ndarray,
    reference: np.ndarray,
    stationary_mask: np.ndarray,
) -> float:
    """Compute root-mean-square error over the stationary hold segment."""
    diff = candidate[stationary_mask] - reference[stationary_mask]
    return float(np.sqrt(np.mean(diff ** 2)))


def compute_phase_lag_ms(
    filtered: np.ndarray,
    reference: np.ndarray,
    timestamps: np.ndarray,
    sweep_mask: np.ndarray,
    *,
    grid_dt_s: float = 0.001,
    max_lag_s: float = 0.6,
) -> float:
    """Estimate step/sweep phase lag (ms) via uniform-grid cross-correlation."""
    t_sweep = timestamps[sweep_mask]
    if t_sweep.size < 10:
        return 0.0

    t0, t1 = float(t_sweep[0]), float(t_sweep[-1])
    if t1 <= t0:
        return 0.0

    t_grid = np.arange(t0, t1, grid_dt_s, dtype=np.float64)
    ref_u = np.interp(t_grid, t_sweep, reference[sweep_mask])
    flt_u = np.interp(t_grid, t_sweep, filtered[sweep_mask])

    ref_dm = ref_u - np.mean(ref_u)
    flt_dm = flt_u - np.mean(flt_u)
    if np.std(ref_dm) < 1e-8 or np.std(flt_dm) < 1e-8:
        return 0.0

    max_shift = min(int(round(max_lag_s / grid_dt_s)), t_grid.size // 2)
    best_lag_steps = 0
    best_corr = -np.inf
    for shift in range(0, max_shift + 1):
        if shift == 0:
            corr = float(np.dot(ref_dm, flt_dm))
        else:
            corr = float(np.dot(ref_dm[:-shift], flt_dm[shift:]))
        if corr > best_corr:
            best_corr = corr
            best_lag_steps = shift

    return float(best_lag_steps * grid_dt_s * 1000.0)


def run_ema_benchmark(
    timestamps: np.ndarray,
    clean_coords: np.ndarray,
    *,
    still_duration_s: float = DEFAULT_STILL_DURATION_S,
    freq_hz: float = 5.0,
    amplitude: float = 0.015,
    output_png: Path = DEFAULT_PNG_PATH,
) -> list[EMABenchmarkMetrics]:
    """Inject tremor, run static EMA for alpha in (0.1, 0.3, 0.7), and save 2-panel plot."""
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

    # Fallback split if a short custom trace was provided
    if not np.any(stationary_mask) or not np.any(sweep_mask):
        mid = t_rel.size // 2
        stationary_mask = np.zeros_like(t_rel, dtype=bool)
        stationary_mask[:mid] = True
        sweep_mask = ~stationary_mask

    filtered_by_alpha: dict[float, np.ndarray] = {
        alpha: ema_filter(raw_x, alpha) for alpha in EMA_ALPHAS
    }

    metrics: list[EMABenchmarkMetrics] = [
        EMABenchmarkMetrics(
            label="Raw + Tremor",
            alpha=None,
            stationary_rmse=compute_stationary_rmse(raw_x, ref_x, stationary_mask),
            phase_lag_ms=compute_phase_lag_ms(raw_x, ref_x, t_rel, sweep_mask),
        )
    ]
    for alpha in EMA_ALPHAS:
        flt = filtered_by_alpha[alpha]
        metrics.append(
            EMABenchmarkMetrics(
                label=f"EMA (alpha={alpha})",
                alpha=alpha,
                stationary_rmse=compute_stationary_rmse(flt, ref_x, stationary_mask),
                phase_lag_ms=compute_phase_lag_ms(flt, ref_x, t_rel, sweep_mask),
            )
        )

    _plot_tradeoff_figure(
        t_rel=t_rel,
        raw_x=raw_x,
        ema_01=filtered_by_alpha[0.1],
        ema_07=filtered_by_alpha[0.7],
        stationary_mask=stationary_mask,
        sweep_mask=sweep_mask,
        metrics=metrics,
        output_png=output_png,
    )
    return metrics


def _plot_tradeoff_figure(
    *,
    t_rel: np.ndarray,
    raw_x: np.ndarray,
    ema_01: np.ndarray,
    ema_07: np.ndarray,
    stationary_mask: np.ndarray,
    sweep_mask: np.ndarray,
    metrics: list[EMABenchmarkMetrics],
    output_png: Path,
) -> None:
    """Plot 2-panel comparison of Raw+Tremor vs. Static EMA (alpha=0.1 vs 0.7)."""
    by_label = {m.label: m for m in metrics}
    m_raw = by_label["Raw + Tremor"]
    m_01 = by_label["EMA (alpha=0.1)"]
    m_07 = by_label["EMA (alpha=0.7)"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), dpi=140)
    fig.suptitle(
        "Week 9 Static EMA Tradeoff: Stationary Tremor Attenuation vs. Sweep Phase Lag",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Stationary Hold (Tremor & Jitter Attenuation)
    t_stat = t_rel[stationary_mask]
    ax1.plot(t_stat, raw_x[stationary_mask], color="#9aa0a6", alpha=0.75, lw=1.1, label="Raw + Tremor")
    ax1.plot(t_stat, ema_07[stationary_mask], color="#e37400", lw=1.4, label="EMA (alpha=0.7)")
    ax1.plot(t_stat, ema_01[stationary_mask], color="#1a73e8", lw=1.8, label="EMA (alpha=0.1)")
    ax1.set_title("Panel 1: Stationary Hold — Tremor & Gaussian Jitter Attenuation", fontsize=11)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Normalized L_8 X")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.text(
        0.015,
        0.06,
        (
            f"Stationary RMSE (jitter):\n"
            f"  Raw+Tremor: {m_raw.stationary_rmse:.5f}\n"
            f"  EMA a=0.7 : {m_07.stationary_rmse:.5f}\n"
            f"  EMA a=0.1 : {m_01.stationary_rmse:.5f}"
        ),
        transform=ax1.transAxes,
        fontsize=8.5,
        family="monospace",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#dadce0"},
    )

    # Panel 2: Rapid Left-Right Sweep (Phase Lag)
    # Show a 4-second window inside the sweep so phase lag is visually crisp
    t_sw = t_rel[sweep_mask]
    zoom_end = min(float(t_sw[0]) + 4.0, float(t_sw[-1]))
    zoom_mask = sweep_mask & (t_rel <= zoom_end)
    t_zoom = t_rel[zoom_mask]

    ax2.plot(t_zoom, raw_x[zoom_mask], color="#9aa0a6", alpha=0.75, lw=1.1, label="Raw + Tremor")
    ax2.plot(t_zoom, ema_07[zoom_mask], color="#e37400", lw=1.5, label="EMA (alpha=0.7)")
    ax2.plot(t_zoom, ema_01[zoom_mask], color="#1a73e8", lw=1.9, label="EMA (alpha=0.1)")
    ax2.set_title("Panel 2: Rapid Left–Right Sweep — Step-Response Phase Lag", fontsize=11)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Normalized L_8 X")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.text(
        0.015,
        0.06,
        (
            f"Step-Response Phase Lag:\n"
            f"  EMA a=0.7 : {m_07.phase_lag_ms:5.1f} ms\n"
            f"  EMA a=0.1 : {m_01.phase_lag_ms:5.1f} ms"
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
    print(f"[Week 9] Saved 2-panel tradeoff figure to {output_png}")


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 9: Live L_8 Trajectory Recorder, Tremor Simulator & Static EMA Benchmark"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Path to save/load the L_8 (timestamp, x, y, z) CSV trace.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Skip live webcam recording and analyze an existing --csv file.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a synthetic 20s hold+sweep trajectory instead of using a webcam.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam index for live recording (default: 0).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable the OpenCV preview window during live recording.",
    )
    parser.add_argument(
        "--freq-hz",
        type=float,
        default=5.0,
        help="Synthetic Parkinsonian tremor frequency in Hz (default: 5.0).",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.015,
        help="Synthetic tremor amplitude in normalized units (default: 0.015).",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=DEFAULT_PNG_PATH,
        help="Output path for the 2-panel tradeoff PNG.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    if args.synthetic:
        timestamps, clean_coords = generate_synthetic_trajectory()
    elif args.analyze_only:
        timestamps, clean_coords = load_l8_trajectory(args.csv)
    else:
        timestamps, clean_coords = record_l8_trajectory(
            csv_path=args.csv,
            camera_index=args.camera_index,
            show_preview=not args.no_preview,
        )

    metrics = run_ema_benchmark(
        timestamps,
        clean_coords,
        freq_hz=args.freq_hz,
        amplitude=args.amplitude,
        output_png=args.output_png,
    )

    print("\n=== Week 9 Static EMA Benchmark Results ===")
    for m in metrics:
        print(
            f"  {m.label:16s} | Stationary RMSE: {m.stationary_rmse:.5f} | "
            f"Phase Lag: {m.phase_lag_ms:5.1f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
