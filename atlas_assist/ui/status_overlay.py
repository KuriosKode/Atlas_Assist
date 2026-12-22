"""Week 16: Compact high-visibility StatusOverlay for the ATLAS-Assist MVP."""

from __future__ import annotations

import cv2
import numpy as np

from atlas_assist.contracts import OSContext, StateSnapshot, SystemState

# BGR color palette per FSM state
STATE_COLORS_BGR: dict[SystemState, tuple[int, int, int]] = {
    SystemState.IDLE: (144, 128, 112),      # Slate Gray
    SystemState.ARMED: (0, 191, 255),       # Amber
    SystemState.ACTUATED: (120, 200, 16),   # Emerald Green
    SystemState.COOLDOWN: (230, 210, 0),    # Cyan
}

_BG_BGR: tuple[int, int, int] = (20, 24, 30)
_BORDER_BGR: tuple[int, int, int] = (70, 80, 95)
_TEXT_PRIMARY_BGR: tuple[int, int, int] = (245, 247, 250)
_TEXT_MUTED_BGR: tuple[int, int, int] = (180, 190, 205)
_BAR_TRACK_BGR: tuple[int, int, int] = (50, 58, 70)


class StatusOverlay:
    """Renders a compact state bar with FSM state, progress bars, OS app, and FPS."""

    def __init__(self, bar_height: int = 88) -> None:
        if bar_height < 60:
            raise ValueError("bar_height must be >= 60")
        self.bar_height = int(bar_height)

    @staticmethod
    def _draw_progress_bar(
        canvas: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        progress: float,
        fill_bgr: tuple[int, int, int],
        label: str,
    ) -> None:
        clamped = float(max(0.0, min(1.0, progress)))
        cv2.putText(
            canvas,
            label,
            (x, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            _TEXT_MUTED_BGR,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (x, y), (x + w, y + h), _BAR_TRACK_BGR, thickness=-1)
        fill_w = int(round(w * clamped))
        if fill_w > 0:
            cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), fill_bgr, thickness=-1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), _BORDER_BGR, thickness=1)

    def draw(
        self,
        frame_bgr: np.ndarray,
        snapshot: StateSnapshot,
        context: OSContext,
        fps: float,
        latency_ms: float,
        last_command: str = "",
        dry_run: bool = False,
    ) -> np.ndarray:
        """Render the status bar onto a writable copy of frame_bgr."""
        canvas = frame_bgr.copy() if not frame_bgr.flags.writeable else frame_bgr
        h, w = canvas.shape[:2]
        bar_h = min(self.bar_height, h)

        # Semi-transparent dark header strip
        roi = canvas[0:bar_h, 0:w]
        overlay_bg = np.full_like(roi, _BG_BGR, dtype=np.uint8)
        cv2.addWeighted(overlay_bg, 0.85, roi, 0.15, 0.0, dst=roi)
        cv2.line(canvas, (0, bar_h - 1), (w, bar_h - 1), _BORDER_BGR, thickness=1)

        state_color = STATE_COLORS_BGR.get(snapshot.state, (144, 128, 112))
        state_text = snapshot.state.name
        if dry_run:
            state_text = f"{state_text} [DRY]"

        # State badge
        badge_w = min(155, max(95, w // 4))
        cv2.rectangle(canvas, (10, 10), (10 + badge_w, 42), state_color, thickness=-1)
        cv2.putText(
            canvas,
            state_text,
            (18, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 18, 22),
            2,
            cv2.LINE_AA,
        )

        # Engagement Gate (500 ms) & Temporal Persistence (160 ms) bars
        bar_x1 = 10 + badge_w + 16
        bar_w = max(60, min(140, (w - bar_x1 - 180) // 2))
        if bar_x1 + bar_w < w - 10:
            self._draw_progress_bar(
                canvas,
                x=bar_x1,
                y=24,
                w=bar_w,
                h=12,
                progress=snapshot.gate_progress,
                fill_bgr=(0, 191, 255),
                label="GATE 500ms",
            )
        bar_x2 = bar_x1 + bar_w + 14
        if bar_x2 + bar_w < w - 10:
            self._draw_progress_bar(
                canvas,
                x=bar_x2,
                y=24,
                w=bar_w,
                h=12,
                progress=snapshot.persistence_progress,
                fill_bgr=(120, 200, 16),
                label="HOLD 160ms",
            )

        # Live FPS & latency
        perf_text = f"FPS: {fps:4.1f} | {latency_ms:4.1f} ms"
        cv2.putText(
            canvas,
            perf_text,
            (max(10, w - 175), 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            _TEXT_PRIMARY_BGR,
            1,
            cv2.LINE_AA,
        )

        # Second row: Active OS app, gesture, and last dispatched command
        cmd_display = last_command if last_command else "none"
        if len(cmd_display) > 52:
            cmd_display = cmd_display[:49] + "..."
        info_text = (
            f"APP: {context.exe_name} | "
            f"GESTURE: {snapshot.active_gesture.name} | "
            f"CMD: {cmd_display}"
        )
        cv2.putText(
            canvas,
            info_text,
            (10, min(bar_h - 12, 68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            _TEXT_PRIMARY_BGR,
            1,
            cv2.LINE_AA,
        )

        return canvas
