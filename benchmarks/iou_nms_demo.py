"""Week 6 Educational Lab: Pure NumPy IoU & Non-Maximum Suppression (NMS).

Solidifies CNN object detection post-processing concepts (such as BlazePalm
anchor decoding and duplicate box suppression) using vectorized NumPy without
calling OpenCV's built-in NMS (`cv2.dnn.NMSBoxes`).

Usage:
    python benchmarks/iou_nms_demo.py
    python benchmarks/iou_nms_demo.py --no-show --save benchmarks/week6_iou_nms.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def compute_iou(
    box: np.ndarray | Sequence[float],
    boxes: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Compute vectorized Intersection-over-Union (IoU) between one box and N boxes.

    Args:
        box: Reference bounding box ``[x1, y1, x2, y2]`` of shape ``(4,)``.
        boxes: Candidate bounding boxes of shape ``(N, 4)`` in ``[x1, y1, x2, y2]``
            format, or an empty sequence / ``(0, 4)`` array.

    Returns:
        1D ``float64`` NumPy array of shape ``(N,)`` with IoU values in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``box`` does not have shape ``(4,)`` or ``boxes`` does not
            have shape ``(N, 4)``.
    """
    box_arr = np.asarray(box, dtype=np.float64)
    if box_arr.shape != (4,):
        raise ValueError(f"Expected box shape (4,), got {box_arr.shape}")

    boxes_arr = np.asarray(boxes, dtype=np.float64)
    if boxes_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if boxes_arr.ndim != 2 or boxes_arr.shape[1] != 4:
        raise ValueError(f"Expected boxes shape (N, 4), got {boxes_arr.shape}")

    inter_x1 = np.maximum(box_arr[0], boxes_arr[:, 0])
    inter_y1 = np.maximum(box_arr[1], boxes_arr[:, 1])
    inter_x2 = np.minimum(box_arr[2], boxes_arr[:, 2])
    inter_y2 = np.minimum(box_arr[3], boxes_arr[:, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    box_area = max(0.0, float(box_arr[2] - box_arr[0])) * max(0.0, float(box_arr[3] - box_arr[1]))
    boxes_area = np.maximum(0.0, boxes_arr[:, 2] - boxes_arr[:, 0]) * np.maximum(
        0.0, boxes_arr[:, 3] - boxes_arr[:, 1]
    )
    union_area = box_area + boxes_area - inter_area

    ious = np.zeros(boxes_arr.shape[0], dtype=np.float64)
    valid = union_area > 0.0
    ious[valid] = inter_area[valid] / union_area[valid]
    return ious


def non_max_suppression(
    boxes: np.ndarray | Sequence[Sequence[float]],
    scores: np.ndarray | Sequence[float],
    iou_threshold: float = 0.45,
) -> list[int]:
    """Perform greedy Non-Maximum Suppression (NMS) in pure NumPy.

    Args:
        boxes: Candidate bounding boxes of shape ``(N, 4)`` in ``[x1, y1, x2, y2]``.
        scores: Confidence scores of shape ``(N,)``.
        iou_threshold: Suppress boxes whose IoU with a higher-scoring kept box
            strictly exceeds ``iou_threshold``. Must be in ``[0.0, 1.0]``.

    Returns:
        List of kept indices ordered by descending confidence score.

    Raises:
        ValueError: If inputs have invalid shapes, mismatched lengths, or
            ``iou_threshold`` is outside ``[0.0, 1.0]``.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in [0.0, 1.0], got {iou_threshold}")

    boxes_arr = np.asarray(boxes, dtype=np.float64)
    scores_arr = np.asarray(scores, dtype=np.float64)

    if boxes_arr.size == 0 and scores_arr.size == 0:
        return []
    if boxes_arr.ndim != 2 or boxes_arr.shape[1] != 4:
        raise ValueError(f"Expected boxes shape (N, 4), got {boxes_arr.shape}")
    if scores_arr.ndim != 1 or scores_arr.shape[0] != boxes_arr.shape[0]:
        raise ValueError(
            f"Expected scores shape ({boxes_arr.shape[0]},), got {scores_arr.shape}"
        )

    order = np.argsort(scores_arr)[::-1]
    keep: list[int] = []

    while order.size > 0:
        best_idx = int(order[0])
        keep.append(best_idx)
        if order.size == 1:
            break

        rest_indices = order[1:]
        ious = compute_iou(boxes_arr[best_idx], boxes_arr[rest_indices])
        order = rest_indices[ious <= iou_threshold]

    return keep


def generate_synthetic_palm_boxes(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate 15 synthetic overlapping palm boxes around two simulated hands.

    Returns:
        Tuple of ``(boxes, scores)`` with shapes ``(15, 4)`` and ``(15,)``.
    """
    rng = np.random.default_rng(seed)

    # Hand 1 (left cluster, 8 overlapping candidate boxes) and Hand 2 (right cluster, 7 boxes)
    hand1_base = np.array([110.0, 150.0, 230.0, 285.0], dtype=np.float64)
    hand2_base = np.array([390.0, 130.0, 515.0, 270.0], dtype=np.float64)

    cluster1_offsets = rng.normal(loc=0.0, scale=12.0, size=(8, 4))
    cluster1_offsets[0] = np.array([0.0, 0.0, 0.0, 0.0])  # Canonical peak box
    cluster1_boxes = hand1_base + cluster1_offsets

    cluster2_offsets = rng.normal(loc=0.0, scale=12.0, size=(7, 4))
    cluster2_offsets[0] = np.array([0.0, 0.0, 0.0, 0.0])  # Canonical peak box
    cluster2_boxes = hand2_base + cluster2_offsets

    boxes = np.vstack([cluster1_boxes, cluster2_boxes])
    boxes[:, 0] = np.clip(boxes[:, 0], 10.0, 620.0)
    boxes[:, 1] = np.clip(boxes[:, 1], 10.0, 460.0)
    boxes[:, 2] = np.maximum(boxes[:, 0] + 40.0, np.clip(boxes[:, 2], 20.0, 630.0))
    boxes[:, 3] = np.maximum(boxes[:, 1] + 40.0, np.clip(boxes[:, 3], 20.0, 470.0))

    scores1 = np.array([0.96, 0.89, 0.84, 0.78, 0.73, 0.68, 0.61, 0.54], dtype=np.float64)
    scores2 = np.array([0.94, 0.87, 0.81, 0.75, 0.69, 0.63, 0.57], dtype=np.float64)
    scores = np.concatenate([scores1, scores2])

    return boxes, scores


def plot_nms_comparison(
    boxes: np.ndarray,
    scores: np.ndarray,
    kept_indices: Sequence[int],
    iou_threshold: float = 0.45,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> "matplotlib.figure.Figure":  # type: ignore[name-defined]
    """Render a side-by-side 'Before NMS' vs. 'After NMS' Matplotlib figure."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    kept_set = set(kept_indices)
    kept_boxes = boxes[list(kept_indices)] if len(kept_indices) > 0 else np.empty((0, 4))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=120)
    titles = [
        f"Before NMS ({len(boxes)} candidate palm boxes)",
        f"After NMS (kept {len(kept_indices)} boxes, IoU <= {iou_threshold:.2f})",
    ]

    for ax, title in zip(axes, titles):
        ax.set_xlim(0, 640)
        ax.set_ylim(480, 0)  # Image coordinate convention (origin top-left)
        ax.set_aspect("equal")
        ax.set_facecolor("#0f172a")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")

        # Draw subtle simulated palm silhouettes
        for cx, cy, label in [(170, 217, "Simulated Hand 1"), (452, 200, "Simulated Hand 2")]:
            palm = patches.Ellipse((cx, cy), width=90, height=110, color="#334155", alpha=0.55)
            ax.add_patch(palm)
            ax.text(
                cx,
                cy,
                label,
                color="#cbd5e1",
                fontsize=8,
                ha="center",
                va="center",
                alpha=0.8,
            )

    # Left panel: Before NMS (all 15 boxes, annotated with score & IoU vs nearest kept box)
    ax_before = axes[0]
    for idx, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box
        is_kept = idx in kept_set
        color = "#22c55e" if is_kept else "#f97316"
        lw = 2.2 if is_kept else 1.2
        ls = "-" if is_kept else "--"

        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=lw,
            linestyle=ls,
            edgecolor=color,
            facecolor="none",
            alpha=0.95 if is_kept else 0.75,
        )
        ax_before.add_patch(rect)

        max_iou = float(np.max(compute_iou(box, kept_boxes))) if len(kept_boxes) > 0 else 0.0
        if is_kept:
            label_text = f"#{idx} s={score:.2f} (KEPT)"
            ax_before.text(
                x1,
                max(14.0, y1 - 5.0),
                label_text,
                color="#22c55e",
                fontsize=7.5,
                fontweight="bold",
                bbox={"facecolor": "#020617", "alpha": 0.75, "pad": 1.5, "edgecolor": "none"},
            )
        elif idx in (1, 2, 9, 10):  # Annotate representative suppressed boxes with IoU
            ax_before.text(
                x2 + 2.0,
                y1 + 10.0 * ((idx % 3) + 1),
                f"#{idx} s={score:.2f}, IoU={max_iou:.2f}",
                color="#fdba74",
                fontsize=7,
                bbox={"facecolor": "#020617", "alpha": 0.65, "pad": 1.0, "edgecolor": "none"},
            )

    # Right panel: After NMS (kept boxes + pairwise IoU annotation)
    ax_after = axes[1]
    for rank, idx in enumerate(kept_indices):
        x1, y1, x2, y2 = boxes[idx]
        score = scores[idx]
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.5,
            edgecolor="#22c55e",
            facecolor="#22c55e",
            alpha=0.12,
        )
        ax_after.add_patch(rect)
        border = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.5,
            edgecolor="#22c55e",
            facecolor="none",
        )
        ax_after.add_patch(border)
        ax_after.text(
            x1,
            max(16.0, y1 - 6.0),
            f"Keep #{rank + 1} (idx={idx}) | score={score:.2f}",
            color="#4ade80",
            fontsize=8.5,
            fontweight="bold",
            bbox={"facecolor": "#020617", "alpha": 0.8, "pad": 2.0, "edgecolor": "none"},
        )

    if len(kept_indices) >= 2:
        inter_kept_iou = float(compute_iou(boxes[kept_indices[0]], [boxes[kept_indices[1]]])[0])
        ax_after.text(
            320.0,
            450.0,
            f"Pairwise IoU between kept hands: {inter_kept_iou:.3f}",
            color="#e2e8f0",
            fontsize=9,
            ha="center",
            bbox={"facecolor": "#1e293b", "alpha": 0.9, "pad": 4.0, "edgecolor": "#475569"},
        )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for the Week 6 IoU & NMS demonstration."""
    parser = argparse.ArgumentParser(
        description="Week 6 Lab: Pure NumPy IoU & Non-Maximum Suppression (NMS) Demo"
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.45,
        help="IoU suppression threshold (default: 0.45)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional output PNG path for the side-by-side comparison figure",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip interactive Matplotlib window display",
    )
    args = parser.parse_args(argv)

    boxes, scores = generate_synthetic_palm_boxes(seed=args.seed)
    kept = non_max_suppression(boxes, scores, iou_threshold=args.iou_threshold)

    print(f"Generated {len(boxes)} candidate palm boxes across 2 simulated hands.")
    print(f"NMS kept {len(kept)} boxes at iou_threshold={args.iou_threshold:.2f}: indices={kept}")
    for idx in kept:
        print(f"  kept idx={idx:2d}  score={scores[idx]:.3f}  box={np.round(boxes[idx], 1).tolist()}")

    plot_nms_comparison(
        boxes=boxes,
        scores=scores,
        kept_indices=kept,
        iou_threshold=args.iou_threshold,
        save_path=args.save,
        show=not args.no_show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
