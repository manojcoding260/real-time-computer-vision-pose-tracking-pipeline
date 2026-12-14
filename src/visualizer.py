"""Visualization helpers: pose landmarks, ROI boxes, status HUD, and FPS overlays."""

from __future__ import annotations

import time
from typing import Any

import cv2
from mediapipe.tasks.python.vision import (
    PoseLandmarksConnections,
    drawing_styles,
    drawing_utils,
)
import numpy as np


class FPSTracker:
    """Tracks exponentially smoothed frames per second (FPS)."""

    def __init__(self, smoothing: float = 0.15) -> None:
        if not (0.0 < smoothing <= 1.0):
            raise ValueError(f"smoothing must be in (0.0, 1.0], got {smoothing}")
        self.smoothing = smoothing
        self._last_time: float | None = None
        self.fps: float = 0.0

    def tick(self) -> float:
        """Advance the timer for a processed frame and return smoothed FPS."""
        now = time.perf_counter()
        if self._last_time is not None:
            dt = now - self._last_time
            if dt > 0.0:
                instant_fps = 1.0 / dt
                self.fps = (
                    instant_fps
                    if self.fps == 0.0
                    else (1.0 - self.smoothing) * self.fps + self.smoothing * instant_fps
                )
        self._last_time = now
        return self.fps


def _resolve_status_color(status_text: str) -> tuple[int, int, int]:
    """Choose a high-contrast BGR status badge color based on detection status."""
    upper = status_text.strip().upper()
    if upper == "POSE DETECTED":
        return (0, 220, 0)
    if upper.startswith("FACE ONLY"):
        return (0, 200, 255)
    return (0, 120, 255)


def draw_pose_landmarks(
    frame: np.ndarray,
    pose_landmarks_list: list[Any] | None,
    *,
    connection_color: tuple[int, int, int] = (0, 255, 0),
    connection_thickness: int = 2,
) -> np.ndarray:
    """Draw MediaPipe pose landmarks and skeleton connections onto `frame`."""
    if not pose_landmarks_list or frame.size == 0:
        return frame

    landmark_style = drawing_styles.get_default_pose_landmarks_style()
    connection_style = drawing_utils.DrawingSpec(
        color=connection_color,
        thickness=connection_thickness,
    )

    for pose_landmarks in pose_landmarks_list:
        drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=pose_landmarks,
            connections=PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=landmark_style,
            connection_drawing_spec=connection_style,
        )
    return frame


def draw_roi_box(
    frame: np.ndarray,
    roi_offset: tuple[int, int],
    roi_size: tuple[int, int],
    *,
    color: tuple[int, int, int] = (255, 200, 0),
    thickness: int = 2,
    label: str = "ROI",
) -> np.ndarray:
    """Draw an active Region-of-Interest rectangle and optional label onto `frame`."""
    ox, oy = roi_offset
    rw, rh = roi_size
    if rw <= 0 or rh <= 0 or frame.size == 0:
        return frame

    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, ox))
    y1 = max(0, min(h - 1, oy))
    x2 = max(x1 + 1, min(w - 1, ox + rw))
    y2 = max(y1 + 1, min(h - 1, oy + rh))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    if label:
        text_y = max(18, y1 - 8)
        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame


def draw_hud(
    frame: np.ndarray,
    fps: float,
    status_text: str,
    *,
    status_color: tuple[int, int, int] = (0, 220, 0),
    angles_deg: dict[str, float] | None = None,
    extra_lines: list[str] | None = None,
) -> np.ndarray:
    """Render a translucent top-left HUD displaying FPS, pose status, and metrics."""
    if frame.size == 0:
        return frame

    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"FPS: {fps:.1f}", (255, 255, 255)),
        (f"Status: {status_text}", status_color),
    ]

    if angles_deg:
        for joint_name, angle_val in angles_deg.items():
            pretty_name = joint_name.replace("_", " ").title()
            lines.append((f"{pretty_name}: {angle_val:.0f} deg", (220, 240, 255)))
    else:
        lines.append(("Joints: Not visible in ROI", (180, 180, 180)))

    if extra_lines:
        for line in extra_lines:
            lines.append((line, (210, 235, 255)))

    pad_x = 10
    pad_y = 8
    line_height = 22
    box_w = 275
    box_h = pad_y * 2 + line_height * len(lines)

    h, w = frame.shape[:2]
    x2 = min(w - 1, 10 + box_w)
    y2 = min(h - 1, 10 + box_h)

    sub = frame[10:y2, 10:x2]
    if sub.size > 0:
        dark_rect = np.full_like(sub, 20)
        cv2.addWeighted(dark_rect, 0.55, sub, 0.45, 0, sub)

    y_cursor = 10 + pad_y + 15
    for text, color in lines:
        cv2.putText(
            frame,
            text,
            (10 + pad_x, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1 if text.startswith("Joints:") else 2,
            cv2.LINE_AA,
        )
        y_cursor += line_height

    return frame


def render_frame(
    display_frame: np.ndarray,
    roi_frame: np.ndarray,
    roi_offset: tuple[int, int],
    fps: float,
    status_text: str,
    *,
    pose_landmarks_list: list[Any] | None = None,
    angles_deg: dict[str, float] | None = None,
    draw_roi: bool = False,
    extra_lines: list[str] | None = None,
) -> np.ndarray:
    """Composite annotated ROI landmarks onto `display_frame` and draw ROI + HUD."""
    output = display_frame.copy()
    ox, oy = roi_offset
    rh, rw = roi_frame.shape[:2]

    if pose_landmarks_list and rh > 0 and rw > 0:
        annotated_roi = roi_frame.copy()
        draw_pose_landmarks(annotated_roi, pose_landmarks_list)
        dh, dw = output.shape[:2]
        paste_x1 = max(0, ox)
        paste_y1 = max(0, oy)
        paste_x2 = min(dw, ox + rw)
        paste_y2 = min(dh, oy + rh)
        if paste_x2 > paste_x1 and paste_y2 > paste_y1:
            src_x1 = paste_x1 - ox
            src_y1 = paste_y1 - oy
            output[paste_y1:paste_y2, paste_x1:paste_x2] = annotated_roi[
                src_y1 : src_y1 + (paste_y2 - paste_y1),
                src_x1 : src_x1 + (paste_x2 - paste_x1),
            ]

    if draw_roi and (ox > 0 or oy > 0 or roi_frame.shape[:2] != display_frame.shape[:2]):
        draw_roi_box(output, (ox, oy), (rw, rh))

    draw_hud(
        output,
        fps=fps,
        status_text=status_text,
        status_color=_resolve_status_color(status_text),
        angles_deg=angles_deg,
        extra_lines=extra_lines,
    )
    return output