"""Week 6 deterministic unit tests: Pure NumPy IoU & Non-Maximum Suppression (NMS)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from benchmarks.iou_nms_demo import (
    compute_iou,
    generate_synthetic_palm_boxes,
    main,
    non_max_suppression,
    plot_nms_comparison,
)


def test_compute_iou_zero_overlap() -> None:
    box = np.array([0.0, 0.0, 10.0, 10.0])
    boxes = np.array(
        [
            [20.0, 20.0, 30.0, 30.0],  # Completely disjoint
            [10.0, 0.0, 20.0, 10.0],   # Touching edge only (zero area overlap)
        ]
    )
    ious = compute_iou(box, boxes)
    assert ious.shape == (2,)
    assert np.allclose(ious, [0.0, 0.0])


def test_compute_iou_identical_boxes() -> None:
    box = np.array([15.0, 25.0, 115.0, 145.0])
    boxes = np.array([[15.0, 25.0, 115.0, 145.0]])
    ious = compute_iou(box, boxes)
    assert ious.shape == (1,)
    assert np.isclose(ious[0], 1.0)


def test_compute_iou_known_partial_overlap() -> None:
    box = np.array([0.0, 0.0, 10.0, 10.0])  # Area = 100
    boxes = np.array([[5.0, 0.0, 15.0, 10.0]])  # Area = 100, Intersection = 50, Union = 150
    ious = compute_iou(box, boxes)
    assert np.isclose(ious[0], 50.0 / 150.0)


def test_compute_iou_empty_boxes() -> None:
    box = np.array([0.0, 0.0, 10.0, 10.0])
    ious_empty_list = compute_iou(box, [])
    ious_empty_arr = compute_iou(box, np.empty((0, 4), dtype=np.float64))
    assert ious_empty_list.shape == (0,)
    assert ious_empty_arr.shape == (0,)


def test_compute_iou_degenerate_zero_area_boxes() -> None:
    box = np.array([10.0, 10.0, 10.0, 10.0])
    boxes = np.array([[10.0, 10.0, 10.0, 10.0]])
    ious = compute_iou(box, boxes)
    assert np.allclose(ious, [0.0])


def test_nms_empty_input_list() -> None:
    assert non_max_suppression([], []) == []
    assert non_max_suppression(np.empty((0, 4)), np.empty((0,))) == []


def test_nms_suppresses_overlapping_keeps_distinct_hands() -> None:
    boxes, scores = generate_synthetic_palm_boxes(seed=42)
    assert boxes.shape == (15, 4)
    assert scores.shape == (15,)

    kept = non_max_suppression(boxes, scores, iou_threshold=0.45)
    assert kept == [0, 8]
    assert compute_iou(boxes[kept[0]], [boxes[kept[1]]])[0] == 0.0


def test_nms_validation_errors() -> None:
    with pytest.raises(ValueError, match="iou_threshold"):
        non_max_suppression([[0, 0, 10, 10]], [0.9], iou_threshold=1.5)
    with pytest.raises(ValueError, match="Expected scores shape"):
        non_max_suppression([[0, 0, 10, 10]], [0.9, 0.8])
    with pytest.raises(ValueError, match="Expected box shape"):
        compute_iou([0, 0, 10], [[0, 0, 10, 10]])


def test_plot_and_cli_headless_export(tmp_path: Path) -> None:
    out_png = tmp_path / "week6_iou_nms.png"
    rc = main(["--no-show", "--save", str(out_png)])
    assert rc == 0
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000

    boxes, scores = generate_synthetic_palm_boxes(seed=42)
    kept = non_max_suppression(boxes, scores, iou_threshold=0.45)
    fig = plot_nms_comparison(boxes, scores, kept, show=False)
    assert len(fig.axes) == 2
