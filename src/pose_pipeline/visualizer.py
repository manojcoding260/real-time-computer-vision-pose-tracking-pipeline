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
            # Ignore huge pause/reconnect stalls (> 2.0s) and clamp micro-bursts
            if 0.0 < dt <= 2.0:
                clamped_dt = max(dt, 1e-4)
                instant_fps = 1.0 / clamped_dt
                self.fps = (
                    instant_fps
                    if self.fps == 0.0
                    else (1.0 - self.smoothing) * self.fps + self.smoothing * instant_fps
                )
        self._last_time = now
        return self.fps


def _draw_shadow_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    font_scale: float = 0.54,
    color: tuple[int, int, int] = (245, 248, 252),
    thickness: int = 1,
) -> None:
    """Draw anti-aliased text with a subtle dark drop shadow for contrast."""
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, (x + 1, y + 1), font, font_scale, (10, 12, 16), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _blend_rect(
    frame: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a clamped rectangle onto `frame`."""
    h, w = frame.shape[:2]
    x1 = max(0, min(w, pt1[0]))
    y1 = max(0, min(h, pt1[1]))
    x2 = max(0, min(w, pt2[0]))
    y2 = max(0, min(h, pt2[1]))
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def draw_pose_landmarks(
    frame: np.ndarray,
    pose_landmarks_list: list[Any] | None,
    *,
    connection_color: tuple[int, int, int] = (60, 220, 120),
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
    color: tuple[int, int, int] = (235, 190, 50),
    thickness: int = 2,
    label: str = "ROI",
) -> np.ndarray:
    """Draw an active ROI frame with an interior pill badge to avoid HUD collisions."""
    ox, oy = roi_offset
    rw, rh = roi_size
    if rw <= 0 or rh <= 0 or frame.size == 0:
        return frame

    h, w = frame.shape[:2]
    if ox >= w or oy >= h or ox + rw <= 0 or oy + rh <= 0:
        return frame

    x1 = max(0, ox)
    y1 = max(0, oy)
    x2 = min(w - 1, ox + rw)
    y2 = min(h - 1, oy + rh)
    if x2 <= x1 or y2 <= y1:
        return frame

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.48, 1)
        pad_x, pad_y = 6, 4
        bx1 = x1 + thickness
        by1 = y1 + thickness
        bx2 = min(x2 - thickness, bx1 + tw + pad_x * 2)
        by2 = min(y2 - thickness, by1 + th + pad_y * 2)
        if bx2 > bx1 and by2 > by1:
            _blend_rect(frame, (bx1, by1), (bx2, by2), (22, 26, 34), 0.82)
            _draw_shadow_text(
                frame,
                label,
                (bx1 + pad_x, by2 - pad_y),
                font_scale=0.48,
                color=color,
                thickness=1,
            )
    return frame


