"""Image preprocessing helpers: resizing, color conversions, and ROI cropping."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ROI:
    """Normalized Region of Interest box in `(x1, y1, x2, y2)` format within `[0.0, 1.0]`."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name, val in (
            ("x1", self.x1),
            ("y1", self.y1),
            ("x2", self.x2),
            ("y2", self.y2),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"ROI coordinate '{name}' must be in [0.0, 1.0], got {val}")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                f"ROI must have non-zero area with x2 > x1 and y2 > y1, got {self}"
            )


@dataclass
class PreprocessResult:
    """Structured outputs produced by preprocessing a single raw BGR frame."""

    display_frame: np.ndarray
    roi_frame: np.ndarray
    rgb_frame: np.ndarray
    gray_frame: np.ndarray | None
    roi_offset: tuple[int, int]  # (offset_x, offset_y) relative to display_frame


def _validate_non_empty_frame(frame: np.ndarray, operation: str) -> tuple[int, int]:
    """Validate that `frame` is a non-empty image array and return `(height, width)`."""
    if frame is None or frame.ndim < 2 or frame.size == 0:
        raise ValueError(f"Cannot {operation} an empty or invalid frame.")
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Frame has invalid spatial dimensions ({w}x{h}).")
    return h, w


def resize_frame(
    frame: np.ndarray,
    target_width: int | None = None,
    target_height: int | None = None,
) -> np.ndarray:
    """Resize a frame, preserving aspect ratio when only one dimension is provided."""
    src_h, src_w = _validate_non_empty_frame(frame, "resize")

    if target_width is None and target_height is None:
        return frame

    if target_width is not None and target_width <= 0:
        raise ValueError(f"target_width must be positive, got {target_width}")
    if target_height is not None and target_height <= 0:
        raise ValueError(f"target_height must be positive, got {target_height}")

    if target_width is not None and target_height is not None:
        new_w, new_h = target_width, target_height
    elif target_width is not None:
        scale = target_width / float(src_w)
        new_h = max(1, round(src_h * scale))
        new_w = max(1, round(src_w * scale))
        
    else:
        assert target_height is not None
        scale = target_height / float(src_h)
        new_h = max(1, round(src_h * scale))
        new_w = max(1, round(src_w * scale))

    if new_w == src_w and new_h == src_h:
        return frame

    interpolation = cv2.INTER_AREA if (new_w < src_w or new_h < src_h) else cv2.INTER_LINEAR
    return cv2.resize(frame, (new_w, new_h), interpolation=interpolation)


def crop_roi(
    frame: np.ndarray,
    roi: ROI | tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop a Region of Interest from `frame` and return `(cropped_frame, (offset_x, offset_y))`."""
    h, w = _validate_non_empty_frame(frame, "crop")

    if roi is None:
        return frame, (0, 0)

    box = roi if isinstance(roi, ROI) else ROI(*roi)

    x1 = max(0, min(w - 1, int(box.x1 * w)))
    y1 = max(0, min(h - 1, int(box.y1 * h)))
    x2 = max(x1 + 1, min(w, int(box.x2 * w)))
    y2 = max(y1 + 1, min(h, int(box.y2 * h)))

    return frame[y1:y2, x1:x2], (x1, y1)


def bgr_to_rgb(bgr_frame: np.ndarray) -> np.ndarray:
    """Convert a BGR image to RGB."""
    _validate_non_empty_frame(bgr_frame, "convert BGR to RGB on")
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


def bgr_to_grayscale(bgr_frame: np.ndarray) -> np.ndarray:
    """Convert a BGR image to single-channel grayscale."""
    _validate_non_empty_frame(bgr_frame, "convert BGR to grayscale on")
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)


def preprocess_frame(
    frame: np.ndarray,
    *,
    target_width: int | None = 480,
    target_height: int | None = None,
    roi: ROI | tuple[float, float, float, float] | None = None,
    include_gray: bool = False,
) -> PreprocessResult:
    """Run frame preprocessing: resize, crop ROI, and produce RGB and optional grayscale views."""
    display_frame = resize_frame(
        frame,
        target_width=target_width,
        target_height=target_height,
    )
    roi_frame, roi_offset = crop_roi(display_frame, roi=roi)
    rgb_frame = bgr_to_rgb(roi_frame)
    gray_frame = bgr_to_grayscale(roi_frame) if include_gray else None

    return PreprocessResult(
        display_frame=display_frame,
        roi_frame=roi_frame,
        rgb_frame=rgb_frame,
        gray_frame=gray_frame,
        roi_offset=roi_offset,
    )