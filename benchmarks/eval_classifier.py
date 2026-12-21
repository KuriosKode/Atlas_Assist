"""Week 12 Evaluator: Hysteresis Stabilization & 6x6 Confusion Matrix Benchmark.

Prompts the user to hold each of the 5 gestures + NONE for 3 seconds each,
evaluates GestureClassifier on both RAW landmarks and 1€-FILTERED landmarks,
prints per-class Precision / Recall / F1-score and gesture-flicker rate
(switches/sec), and saves a 6x6 confusion matrix heatmap PNG to:
    benchmarks/week12_confusion_matrix.png
"""

from __future__ import annotations

import argparse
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_assist.contracts import GestureType, HandLandmarks, NormalizedHandFeatures  # noqa: E402
from atlas_assist.filtering.one_euro_filter import OneEuroFilterND  # noqa: E402
from atlas_assist.geometry.hand_normalizer import HandNormalizer  # noqa: E402
from atlas_assist.gestures.classifier import GestureClassifier  # noqa: E402

EVAL_CLASSES: tuple[GestureType, ...] = (
    GestureType.CLOSED_FIST,
    GestureType.OPEN_PALM,
    GestureType.INDEX_POINT,
    GestureType.THUMB_INDEX_PINCH,
    GestureType.VICTORY_V,
    GestureType.NONE,
)
CLASS_LABELS: tuple[str, ...] = tuple(g.name for g in EVAL_CLASSES)
DEFAULT_HOLD_S: float = 3.0
DEFAULT_PREP_S: float = 1.5
DEFAULT_PNG_PATH: Path = _REPO_ROOT / "benchmarks" / "week12_confusion_matrix.png"


@dataclass(frozen=True)
class ClassMetrics:
    """Per-class Precision, Recall, F1-score, and support."""

    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class EvalSummary:
    """Full evaluation metrics for one pipeline (Raw or 1€-Filtered)."""

    name: str
    confusion_matrix: np.ndarray
    per_class: list[ClassMetrics]
    accuracy: float
    macro_f1: float
    flicker_count: int
    flicker_rate_hz: float


def compute_confusion_and_metrics(
    name: str,
    y_true: list[GestureType],
    y_pred: list[GestureType],
    total_duration_s: float,
) -> EvalSummary:
    """Compute 6x6 confusion matrix, per-class P/R/F1, and flicker rate."""
    n_cls = len(EVAL_CLASSES)
    idx_map = {g: i for i, g in enumerate(EVAL_CLASSES)}
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)

    for gt, pr in zip(y_true, y_pred):
        cm[idx_map[gt], idx_map[pr]] += 1

    per_class: list[ClassMetrics] = []
    for i, g in enumerate(EVAL_CLASSES):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class.append(
            ClassMetrics(
                label=g.name,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
            )
        )

    total = int(np.sum(cm))
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0
    macro_f1 = float(np.mean([m.f1 for m in per_class]))

    # Count class transitions within each held segment (excluding expected between-class transitions)
    flickers = 0
    for k in range(1, len(y_pred)):
        if y_true[k] == y_true[k - 1] and y_pred[k] != y_pred[k - 1]:
            flickers += 1
    flicker_rate = flickers / max(total_duration_s, 1e-6)

    return EvalSummary(
        name=name,
        confusion_matrix=cm,
        per_class=per_class,
        accuracy=accuracy,
        macro_f1=macro_f1,
        flicker_count=flickers,
        flicker_rate_hz=flicker_rate,
    )


def collect_live_session(
    *,
    hold_s: float = DEFAULT_HOLD_S,
    prep_s: float = DEFAULT_PREP_S,
    camera_index: int = 0,
    min_cutoff: float = 1.0,
    beta: float = 0.05,
) -> tuple[list[GestureType], list[GestureType], list[GestureType], float]:
    """Interactively prompt user for 3s per class and record Raw vs 1€-Filtered predictions."""
    from atlas_assist.sensing.landmark_extractor import LandmarkExtractor, draw_landmarks_overlay
    from atlas_assist.sensing.threaded_camera import ThreadedCamera

    normalizer = HandNormalizer()
    flt = OneEuroFilterND(min_cutoff=min_cutoff, beta=beta, d_cutoff=1.0)
    clf_raw = GestureClassifier()
    clf_flt = GestureClassifier()

    y_true: list[GestureType] = []
    y_pred_raw: list[GestureType] = []
    y_pred_flt: list[GestureType] = []
    total_recorded_s = 0.0

    with ThreadedCamera(camera_index=camera_index) as camera:
        with LandmarkExtractor(num_hands=1) as extractor:
            last_seen_id = -1
            for target_gesture in EVAL_CLASSES:
                # 1. Brief preparation countdown
                t_prep_start = time.monotonic()
                while time.monotonic() - t_prep_start < prep_s:
                    if not camera.wait_for_next_frame(last_seen_id=last_seen_id, timeout_s=0.1):
                        continue
                    frame = camera.read_latest(last_seen_id=last_seen_id)
                    if frame is None:
                        continue
                    last_seen_id = frame.frame_id
                    landmarks = extractor.process(frame)
                    vis = frame.bgr.copy()
                    draw_landmarks_overlay(vis, landmarks)
                    rem = max(0.0, prep_s - (time.monotonic() - t_prep_start))
                    cv2.putText(
                        vis,
                        f"GET READY: {target_gesture.name} ({rem:.1f}s)",
                        (16, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 200, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Week 12: 6-Class Gesture Evaluator", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        cv2.destroyAllWindows()
                        return y_true, y_pred_raw, y_pred_flt, total_recorded_s

                # 2. Active 3-second recording window
                clf_raw.reset()
                clf_flt.reset()
                flt.reset()
                t_hold_start = time.monotonic()
                while True:
                    elapsed = time.monotonic() - t_hold_start
                    if elapsed >= hold_s:
                        break
                    if not camera.wait_for_next_frame(last_seen_id=last_seen_id, timeout_s=0.1):
                        continue
                    frame = camera.read_latest(last_seen_id=last_seen_id)
                    if frame is None:
                        continue
                    last_seen_id = frame.frame_id

                    landmarks = extractor.process(frame)
                    vis = frame.bgr.copy()
                    draw_landmarks_overlay(vis, landmarks)

                    if landmarks.detected and landmarks.coords_norm is not None:
                        raw_coords = landmarks.coords_norm
                        raw_feats = normalizer.extract(landmarks)

                        flt_coords = flt.filter(raw_coords, landmarks.timestamp)
                        flt_landmarks = HandLandmarks(
                            frame_id=landmarks.frame_id,
                            timestamp=landmarks.timestamp,
                            detected=True,
                            handedness=landmarks.handedness,
                            confidence=landmarks.confidence,
                            coords_norm=flt_coords,
                        )
                        flt_feats = normalizer.extract(flt_landmarks)

                        if raw_feats is not None and flt_feats is not None:
                            pred_raw = clf_raw.predict(raw_feats, raw_coords)
                            pred_flt = clf_flt.predict(flt_feats, flt_coords)
                            y_true.append(target_gesture)
                            y_pred_raw.append(pred_raw.gesture)
                            y_pred_flt.append(pred_flt.gesture)
                    else:
                        flt.reset()
                        clf_raw.reset()
                        clf_flt.reset()

                    rem = max(0.0, hold_s - elapsed)
                    cv2.putText(
                        vis,
                        f"HOLD: {target_gesture.name} ({rem:.1f}s)",
                        (16, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Week 12: 6-Class Gesture Evaluator", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        cv2.destroyAllWindows()
                        return y_true, y_pred_raw, y_pred_flt, total_recorded_s

                total_recorded_s += hold_s

    cv2.destroyAllWindows()
    return y_true, y_pred_raw, y_pred_flt, total_recorded_s


def simulate_synthetic_session(
    *,
    hold_s: float = DEFAULT_HOLD_S,
    fps: float = 30.0,
    seed: int = 42,
) -> tuple[list[GestureType], list[GestureType], list[GestureType], float]:
    """Generate a synthetic 6-class 3s/class session with boundary jitter for offline testing."""
    rng = np.random.default_rng(seed)
    n_per_class = int(round(hold_s * fps))
    dt = 1.0 / fps

    # Canonical curl angles + pinch_ratio + L_8/L_12 separation per class
    prototypes: dict[GestureType, tuple[dict[str, float], float, float]] = {
        GestureType.CLOSED_FIST: (
            {"thumb": 65.0, "index": 135.0, "middle": 135.0, "ring": 135.0, "pinky": 135.0},
            0.35,
            0.15,
        ),
        GestureType.OPEN_PALM: (
            {"thumb": 18.0, "index": 15.0, "middle": 15.0, "ring": 15.0, "pinky": 15.0},
            0.65,
            0.35,
        ),
        GestureType.INDEX_POINT: (
            {"thumb": 50.0, "index": 18.0, "middle": 120.0, "ring": 125.0, "pinky": 130.0},
            0.55,
            0.40,
        ),
        GestureType.THUMB_INDEX_PINCH: (
            {"thumb": 25.0, "index": 30.0, "middle": 22.0, "ring": 22.0, "pinky": 22.0},
            0.19,  # Near 0.20 boundary so raw tremor causes flicker, while 1€+hysteresis holds
            0.35,
        ),
        GestureType.VICTORY_V: (
            {"thumb": 50.0, "index": 18.0, "middle": 20.0, "ring": 120.0, "pinky": 125.0},
            0.55,
            0.35,
        ),
        GestureType.NONE: (
            {"thumb": 40.0, "index": 78.0, "middle": 75.0, "ring": 75.0, "pinky": 75.0},
            0.40,
            0.18,
        ),
    }

    clf_raw = GestureClassifier()
    clf_flt = GestureClassifier()
    flt = OneEuroFilterND(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)

    y_true: list[GestureType] = []
    y_pred_raw: list[GestureType] = []
    y_pred_flt: list[GestureType] = []
    t_now = 0.0

    for gt in EVAL_CLASSES:
        base_angles, base_pinch, base_sep = prototypes[gt]
        clf_raw.reset()
        clf_flt.reset()
        flt.reset()

        for step in range(n_per_class):
            t_now += dt
            tremor = 0.04 * np.sin(2.0 * np.pi * 5.0 * t_now)
            # Encode noisy features into a synthetic (21, 3) vector for 1€ filtering
            vec = np.array(
                [
                    base_angles["thumb"] + float(rng.normal(0.0, 5.0)),
                    base_angles["index"] + float(rng.normal(0.0, 6.0)),
                    base_angles["middle"] + float(rng.normal(0.0, 6.0)),
                    base_angles["ring"] + float(rng.normal(0.0, 6.0)),
                    base_angles["pinky"] + float(rng.normal(0.0, 6.0)),
                    base_pinch + tremor + float(rng.normal(0.0, 0.025)),
                    base_sep + float(rng.normal(0.0, 0.02)),
                ],
                dtype=np.float32,
            )
            vec_flt = flt.filter(vec, t_now)

            dummy_coords = np.full((21, 3), 0.5, dtype=np.float32)

            def _make_feats(v: np.ndarray, ts: float) -> NormalizedHandFeatures:
                rel = np.zeros((21, 3), dtype=np.float32)
                rel[8] = [float(v[6]) * 0.5, 1.0, 0.0]
                rel[12] = [-float(v[6]) * 0.5, 1.0, 0.0]
                return NormalizedHandFeatures(
                    timestamp=ts,
                    rel_coords=rel,
                    palm_scale=0.2,
                    finger_curl_angles={
                        "thumb": float(v[0]),
                        "index": float(v[1]),
                        "middle": float(v[2]),
                        "ring": float(v[3]),
                        "pinky": float(v[4]),
                    },
                    pinch_ratio=float(v[5]),
                )

            pred_raw = clf_raw.predict(_make_feats(vec, t_now), dummy_coords)
            pred_flt = clf_flt.predict(_make_feats(vec_flt, t_now), dummy_coords)

            y_true.append(gt)
            y_pred_raw.append(pred_raw.gesture)
            y_pred_flt.append(pred_flt.gesture)

    return y_true, y_pred_raw, y_pred_flt, hold_s * len(EVAL_CLASSES)


def plot_confusion_matrices(
    raw_summary: EvalSummary,
    flt_summary: EvalSummary,
    output_png: Path = DEFAULT_PNG_PATH,
) -> None:
    """Save side-by-side 6x6 confusion matrix heatmaps (Raw vs. 1€-Filtered)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=140, constrained_layout=True)
    fig.suptitle(
        "Week 12: 6x6 Gesture Confusion Matrix (Raw vs. 1€-Filtered + Hysteresis)",
        fontsize=13,
        fontweight="bold",
    )

    for ax, summary in zip(axes, (raw_summary, flt_summary)):
        cm = summary.confusion_matrix
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"{summary.name}\nAcc: {summary.accuracy * 100:.1f}% | "
            f"Macro-F1: {summary.macro_f1:.3f} | "
            f"Flicker: {summary.flicker_count} ({summary.flicker_rate_hz:.2f}/s)",
            fontsize=10,
        )
        ax.set_xticks(range(len(CLASS_LABELS)))
        ax.set_yticks(range(len(CLASS_LABELS)))
        ax.set_xticklabels(CLASS_LABELS, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(CLASS_LABELS, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")

        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                pct = cm_norm[r, c] * 100.0
                color = "white" if cm_norm[r, c] > 0.55 else "black"
                ax.text(
                    c,
                    r,
                    f"{val}\n({pct:.0f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7.5,
                )

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Row-Normalized Recall")
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)
    print(f"[Week 12] Saved 6x6 confusion matrix heatmap to {output_png}")


def _print_summary(summary: EvalSummary) -> None:
    print(
        f"\n=== {summary.name} ===\n"
        f"Accuracy: {summary.accuracy * 100:.2f}% | Macro-F1: {summary.macro_f1:.3f} | "
        f"Flickers: {summary.flicker_count} ({summary.flicker_rate_hz:.2f} switches/s)"
    )
    print(f"  {'Class':20s} | {'Precision':>9s} | {'Recall':>9s} | {'F1':>9s} | {'Support':>7s}")
    print("  " + "-" * 64)
    for m in summary.per_class:
        print(
            f"  {m.label:20s} | {m.precision:9.3f} | {m.recall:9.3f} | "
            f"{m.f1:9.3f} | {m.support:7d}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Week 12: 6-Class Gesture Classifier Evaluator & 6x6 Confusion Matrix"
    )
    parser.add_argument("--hold-s", type=float, default=DEFAULT_HOLD_S)
    parser.add_argument("--prep-s", type=float, default=DEFAULT_PREP_S)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true", help="Run offline synthetic evaluation.")
    parser.add_argument("--output-png", type=Path, default=DEFAULT_PNG_PATH)
    args = parser.parse_args(argv)

    if args.synthetic:
        y_true, y_raw, y_flt, total_s = simulate_synthetic_session(hold_s=args.hold_s)
    else:
        y_true, y_raw, y_flt, total_s = collect_live_session(
            hold_s=args.hold_s,
            prep_s=args.prep_s,
            camera_index=args.camera_index,
        )

    if not y_true:
        print("[Week 12] No samples collected; exiting.")
        return 1

    raw_summary = compute_confusion_and_metrics("Raw Landmarks", y_true, y_raw, total_s)
    flt_summary = compute_confusion_and_metrics("1€-Filtered + Hysteresis", y_true, y_flt, total_s)

    _print_summary(raw_summary)
    _print_summary(flt_summary)
    plot_confusion_matrices(raw_summary, flt_summary, output_png=args.output_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
