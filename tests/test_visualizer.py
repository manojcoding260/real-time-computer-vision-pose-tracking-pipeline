"""Tests for visualizer helpers: FPSTracker, draw_roi_box, and draw_pose_landmarks."""

import numpy as np
import pytest

from pose_pipeline.visualizer import FPSTracker, draw_pose_landmarks, draw_roi_box


def test_fps_tracker_validation_and_tick() -> None:
    with pytest.raises(ValueError):
        FPSTracker(smoothing=0.0)
    with pytest.raises(ValueError):
        FPSTracker(smoothing=1.5)

    tracker = FPSTracker(smoothing=0.2)
    assert tracker.tick() == 0.0
    assert tracker.tick() >= 0.0


def test_draw_roi_box_and_empty_landmarks() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    out = draw_roi_box(frame, (20, 20), (100, 100), label="ROI")
    assert out.shape == (200, 300, 3)
    assert out.sum() > 0

    same = draw_pose_landmarks(frame, None)
    assert same is frame
