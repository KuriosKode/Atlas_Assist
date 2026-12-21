"""Week 1: Image tensors, color spaces, and zero-copy ROI slicing.

Implements deterministic pure tensor operations (centered zero-copy ROI slicing,
BGR-to-RGB/HSV conversion, non-mutating 2x2 diagnostic grid assembly) decoupled
from the live OpenCV webcam inspection loop.

Safety & privacy invariants (R02, R05, R08, R12, R18):
- 100% local CPU operation; no network I/O, no OS input injection.
- Input BGR buffers are never mutated in place during ROI slicing, conversion,
  or diagnostic rendering.
- No camera frames or window titles are persisted to disk.
- Camera handle and GUI windows are unconditionally released on exit or fault.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

DEFAULT_FRAME_WIDTH: int = 640
DEFAULT_FRAME_HEIGHT: int = 480
DEFAULT_ROI_SIZE: int = 400
WINDOW_NAME: str = "ATLAS-Assist W01 - Frame Inspector [DRY-RUN / NO INPUT]"

_GRID_BG_VALUE: int = 24
_HEADER_BG_BGR: tuple[int, int, int] = (18, 22, 28)
_HEADER_TEXT_BGR: tuple[int, int, int] = (245, 247, 250)
_DIVIDER_BGR: tuple[int, int, int] = (90, 100, 115)
_ROI_BOX_BGR: tuple[int, int, int] = (0, 200, 83)


@dataclass(frozen=True)
class FrameInspection:
    """Immutable-by-contract result of inspecting a single BGR camera frame."""

    frame_bgr: np.ndarray
    roi_bgr: np.ndarray
    roi_bounds: tuple[int, int, int, int]
    roi_rgb: np.ndarray
    roi_hsv: np.ndarray
    hue_channel: np.ndarray
    value_channel: np.ndarray
    shares_memory: bool


@dataclass(frozen=True)
class TensorSummary:
    """Scalar startup diagnostic summary for a validated frame and ROI."""

    frame_shape: tuple[int, int, int]
    roi_shape: tuple[int, int, int]
    dtype: str
    pixel_min: int
    pixel_max: int
    shares_memory: bool


def validate_bgr_frame(frame: Any) -> None:
    """Validate that `frame` is a non-empty 3-channel uint8 BGR NumPy tensor.

    Raises:
        ValueError: If `frame` is None, not an ndarray, not 3D (H, W, 3), empty,
            or has a dtype other than uint8 (preventing implicit float64 casts).
    """
    if not isinstance(frame, np.ndarray):
        raise ValueError("INVALID_FRAME: Expected frame to be a numpy.ndarray.")
    if frame.dtype != np.uint8:
        raise ValueError(
            f"INVALID_FRAME: Expected uint8 frame tensor, got dtype={frame.dtype}."
        )
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"INVALID_FRAME: Expected 3-channel (H, W, 3) tensor, got shape={frame.shape}."
        )
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError(
            f"INVALID_FRAME: Expected non-empty spatial dimensions, got shape={frame.shape}."
        )


def compute_centered_roi_bounds(
    height: int,
    width: int,
    roi_height: int = DEFAULT_ROI_SIZE,
    roi_width: int = DEFAULT_ROI_SIZE,
) -> tuple[int, int, int, int]:
    """Compute `(x0, y0, x1, y1)` bounds for a centered ROI within `(height, width)`.

    Raises:
        ValueError: If ROI dimensions are non-positive or exceed frame dimensions.
    """
    if roi_height <= 0 or roi_width <= 0:
        raise ValueError(
            f"INVALID_ROI: ROI dimensions must be positive, got ({roi_height}, {roi_width})."
        )
    if height < roi_height or width < roi_width:
        raise ValueError(
            f"INVALID_ROI: Frame ({height}x{width}) is smaller than requested ROI "
            f"({roi_height}x{roi_width})."
        )
    y0 = (height - roi_height) // 2
    x0 = (width - roi_width) // 2
    return (x0, y0, x0 + roi_width, y0 + roi_height)


def slice_centered_roi(
    frame_bgr: np.ndarray,
    roi_height: int = DEFAULT_ROI_SIZE,
    roi_width: int = DEFAULT_ROI_SIZE,
) -> np.ndarray:
    """Return a centered `(roi_height, roi_width, 3)` zero-copy NumPy view of `frame_bgr`."""
    validate_bgr_frame(frame_bgr)
    x0, y0, x1, y1 = compute_centered_roi_bounds(
        height=frame_bgr.shape[0],
        width=frame_bgr.shape[1],
        roi_height=roi_height,
        roi_width=roi_width,
    )
    roi_bgr = frame_bgr[y0:y1, x0:x1]
    if not np.shares_memory(frame_bgr, roi_bgr):
        raise RuntimeError("ROI slice violated zero-copy memory-sharing invariant.")
    return roi_bgr


def convert_roi_color_spaces(roi_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a BGR ROI tensor to distinct RGB and HSV uint8 tensors without mutation.

    Returns:
        Tuple `(roi_rgb, roi_hsv)` where both arrays have shape `(H, W, 3)` and
        dtype `uint8`, and neither shares memory with `roi_bgr`.
    """
    validate_bgr_frame(roi_bgr)
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    return roi_rgb, roi_hsv


def inspect_frame(
    frame_bgr: np.ndarray,
    roi_height: int = DEFAULT_ROI_SIZE,
    roi_width: int = DEFAULT_ROI_SIZE,
) -> FrameInspection:
    """Slice centered zero-copy ROI and compute RGB/HSV diagnostic views for `frame_bgr`."""
    validate_bgr_frame(frame_bgr)
    bounds = compute_centered_roi_bounds(
        height=frame_bgr.shape[0],
        width=frame_bgr.shape[1],
        roi_height=roi_height,
        roi_width=roi_width,
    )
    x0, y0, x1, y1 = bounds
    roi_bgr = frame_bgr[y0:y1, x0:x1]
    shares_mem = bool(np.shares_memory(frame_bgr, roi_bgr))
    if not shares_mem:
        raise RuntimeError("ROI slice violated zero-copy memory-sharing invariant.")

    roi_rgb, roi_hsv = convert_roi_color_spaces(roi_bgr)
    hue_channel = roi_hsv[:, :, 0]
    value_channel = roi_hsv[:, :, 2]

    return FrameInspection(
        frame_bgr=frame_bgr,
        roi_bgr=roi_bgr,
        roi_bounds=bounds,
        roi_rgb=roi_rgb,
        roi_hsv=roi_hsv,
        hue_channel=hue_channel,
        value_channel=value_channel,
        shares_memory=shares_mem,
    )


def summarize_tensors(inspection: FrameInspection) -> TensorSummary:
    """Compute scalar startup tensor metadata (shape, dtype, min/max, shares_memory)."""
    validate_bgr_frame(inspection.frame_bgr)
    validate_bgr_frame(inspection.roi_bgr)
    h, w, c = inspection.frame_bgr.shape
    rh, rw, rc = inspection.roi_bgr.shape
    return TensorSummary(
        frame_shape=(int(h), int(w), int(c)),
        roi_shape=(int(rh), int(rw), int(rc)),
        dtype=str(inspection.frame_bgr.dtype),
        pixel_min=int(inspection.frame_bgr.min()),
        pixel_max=int(inspection.frame_bgr.max()),
        shares_memory=bool(
            np.shares_memory(inspection.frame_bgr, inspection.roi_bgr)
        ),
    )


def format_startup_diagnostics(
    summary: TensorSummary,
    backend_name: str,
    actual_resolution: tuple[int, int],
) -> str:
    """Format one-time startup diagnostic report (no image pixels or window titles)."""
    actual_w, actual_h = actual_resolution
    return (
        "[ATLAS-Assist W01 Frame Inspector]\n"
        f"  camera_backend    : {backend_name}\n"
        f"  actual_resolution : {actual_w}x{actual_h}\n"
        f"  frame_shape       : {summary.frame_shape}\n"
        f"  roi_shape         : {summary.roi_shape}\n"
        f"  dtype             : {summary.dtype}\n"
        f"  pixel_min_max     : min={summary.pixel_min}, max={summary.pixel_max}\n"
        f"  roi_shares_memory : {summary.shares_memory}"
    )


def _draw_tile_header(
    grid: np.ndarray,
    top_y: int,
    left_x: int,
    tile_width: int,
    tile_height: int,
    label: str,
) -> None:
    """Render a high-contrast header bar inside a single diagnostic quadrant."""
    banner_h = min(28, tile_height)
    grid[top_y : top_y + banner_h, left_x : left_x + tile_width] = _HEADER_BG_BGR
    if banner_h >= 20 and tile_width >= 80:
        cv2.putText(
            grid,
            label,
            (left_x + 10, top_y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            _HEADER_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )


def build_diagnostic_grid(inspection: FrameInspection) -> np.ndarray:
    """Assemble a 2x2 uint8 BGR diagnostic grid without mutating input buffers.

    Quadrants (UI02):
      - Top-Left     : Original BGR frame with centered ROI rectangle overlay.
      - Top-Right    : Cropped RGB ROI (converted back to BGR for OpenCV display).
      - Bottom-Left  : Cropped HSV Hue channel (H, uint8 grayscale view).
      - Bottom-Right : Cropped HSV Value / luminance channel (V, uint8 grayscale view).
    """
    validate_bgr_frame(inspection.frame_bgr)
    h, w, _ = inspection.frame_bgr.shape
    roi_h, roi_w, _ = inspection.roi_rgb.shape
    if roi_h > h or roi_w > w:
        raise ValueError(
            f"INVALID_ROI: ROI ({roi_h}x{roi_w}) exceeds frame ({h}x{w})."
        )

    grid = np.full((2 * h, 2 * w, 3), _GRID_BG_VALUE, dtype=np.uint8)
    pad_y = (h - roi_h) // 2
    pad_x = (w - roi_w) // 2

    # Top-Left: Original BGR copied into grid tile + ROI rectangle drawn on grid copy.
    tl = grid[0:h, 0:w]
    np.copyto(tl, inspection.frame_bgr)
    x0, y0, x1, y1 = inspection.roi_bounds
    cv2.rectangle(tl, (x0, y0), (x1 - 1, y1 - 1), _ROI_BOX_BGR, 2)

    # Top-Right: Cropped RGB converted back to BGR for accurate OpenCV display.
    roi_display_bgr = cv2.cvtColor(inspection.roi_rgb, cv2.COLOR_RGB2BGR)
    np.copyto(
        grid[pad_y : pad_y + roi_h, w + pad_x : w + pad_x + roi_w],
        roi_display_bgr,
    )

    # Bottom-Left: HSV Hue channel (H).
    hue_bgr = cv2.cvtColor(inspection.hue_channel, cv2.COLOR_GRAY2BGR)
    np.copyto(
        grid[h + pad_y : h + pad_y + roi_h, pad_x : pad_x + roi_w],
        hue_bgr,
    )

    # Bottom-Right: HSV Value (luminance) channel (V).
    val_bgr = cv2.cvtColor(inspection.value_channel, cv2.COLOR_GRAY2BGR)
    np.copyto(
        grid[h + pad_y : h + pad_y + roi_h, w + pad_x : w + pad_x + roi_w],
        val_bgr,
    )

    # Headers and quadrant dividers.
    _draw_tile_header(
        grid, 0, 0, w, h, f"1. Original BGR + {roi_w}x{roi_h} ROI [q/ESC: exit]"
    )
    _draw_tile_header(grid, 0, w, w, h, "2. Cropped RGB (BGR display)")
    _draw_tile_header(grid, h, 0, w, h, "3. HSV Hue Channel (H)")
    _draw_tile_header(grid, h, w, w, h, "4. HSV Value / Luminance (V)")

    grid[h : h + 1, :] = _DIVIDER_BGR
    grid[:, w : w + 1] = _DIVIDER_BGR

    return grid


def _try_open_capture(
    capture_factory: Callable[..., Any],
    camera_index: int,
    backend_flag: Optional[int],
    width: int,
    height: int,
) -> Optional[Any]:
    """Attempt to open and configure a single VideoCapture backend cleanly."""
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
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        return cap
    except Exception:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return None


def open_camera_with_fallback(
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    platform: Optional[str] = None,
) -> tuple[Any, str]:
    """Open webcam at nominal `width x height`, trying `CAP_DSHOW` first on Windows.

    Returns:
        Tuple `(capture_handle, backend_name)` where `backend_name` is `"CAP_DSHOW"`
        or `"DEFAULT"`.

    Raises:
        ValueError: If `camera_index < 0` or requested resolution is non-positive.
        RuntimeError: With `CAMERA_LOST` prefix if all candidate backends fail.
    """
    if camera_index < 0:
        raise ValueError(f"camera_index must be >= 0, got {camera_index}.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Nominal resolution must be positive, got {width}x{height}.")

    active_platform = sys.platform if platform is None else platform
    if active_platform == "win32":
        cap = _try_open_capture(
            capture_factory=capture_factory,
            camera_index=camera_index,
            backend_flag=cv2.CAP_DSHOW,
            width=width,
            height=height,
        )
        if cap is not None:
            return cap, "CAP_DSHOW"

    cap = _try_open_capture(
        capture_factory=capture_factory,
        camera_index=camera_index,
        backend_flag=None,
        width=width,
        height=height,
    )
    if cap is not None:
        return cap, "DEFAULT"

    raise RuntimeError(
        f"CAMERA_LOST: Failed to open webcam index {camera_index} "
        "(tried CAP_DSHOW and default backend)."
    )


def _is_window_closed(
    window_name: str,
    imshow_fn: Callable[[str, np.ndarray], None],
    window_visible_fn: Optional[Callable[[str], bool]],
) -> bool:
    """Check whether the user closed the GUI window via title-bar close control."""
    if window_visible_fn is not None:
        return not window_visible_fn(window_name)
    if imshow_fn is cv2.imshow:
        try:
            return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1.0
        except cv2.error:
            return True
    return False


def run_frame_inspector(
    camera_index: int = 0,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
    roi_size: int = DEFAULT_ROI_SIZE,
    max_frames: Optional[int] = None,
    window_name: str = WINDOW_NAME,
    capture_factory: Callable[..., Any] = cv2.VideoCapture,
    imshow_fn: Callable[[str, np.ndarray], None] = cv2.imshow,
    wait_key_fn: Callable[[int], int] = cv2.waitKey,
    destroy_windows_fn: Callable[[], None] = cv2.destroyAllWindows,
    window_visible_fn: Optional[Callable[[str], bool]] = None,
    output_fn: Callable[[str], None] = print,
    platform: Optional[str] = None,
) -> int:
    """Run live Week 1 webcam diagnostic grid loop; return 0 on clean exit, 1 on fault."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive when specified, got {max_frames}.")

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

    printed_startup = False
    frames_processed = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                output_fn(
                    "[ERROR] CAMERA_LOST: Camera stream ended or failed to return a frame."
                )
                return 1

            try:
                inspection = inspect_frame(
                    frame_bgr=frame_bgr,
                    roi_height=roi_size,
                    roi_width=roi_size,
                )
            except (ValueError, RuntimeError) as exc:
                actual_shape = (
                    frame_bgr.shape if isinstance(frame_bgr, np.ndarray) else type(frame_bgr)
                )
                output_fn(
                    f"[ERROR] {exc} (actual captured frame: {actual_shape})."
                )
                return 1

            if not printed_startup:
                summary = summarize_tensors(inspection)
                actual_res = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
                output_fn(
                    format_startup_diagnostics(
                        summary=summary,
                        backend_name=backend_name,
                        actual_resolution=actual_res,
                    )
                )
                printed_startup = True

            grid = build_diagnostic_grid(inspection)
            imshow_fn(window_name, grid)
            window_created = True
            frames_processed += 1

            key = wait_key_fn(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return 0

            if _is_window_closed(window_name, imshow_fn, window_visible_fn):
                return 0

            if max_frames is not None and frames_processed >= max_frames:
                return 0
    except KeyboardInterrupt:
        return 0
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


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ATLAS-Assist Week 1: Live frame tensor, ROI, and color-space inspector."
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
        "--roi-size",
        type=int,
        default=DEFAULT_ROI_SIZE,
        help=f"Centered square ROI size in pixels (default: {DEFAULT_ROI_SIZE}).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit for bounded smoke verification.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -m atlas_assist.sensing.frame_inspector`."""
    args = _build_arg_parser().parse_args(argv)
    return run_frame_inspector(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        roi_size=args.roi_size,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
