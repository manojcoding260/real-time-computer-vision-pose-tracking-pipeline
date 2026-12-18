"""Tests for visualizer helpers: FPSTracker, draw_roi_box, and draw_pose_landmarks."""

from unittest.mock import patch

import numpy as np
import pytest

from pose_pipeline.visualizer import FPSTracker, draw_pose_landmarks, draw_roi_box


def test_fps_tracker_validation_and_tick() -> None:
    with pytest.raises(ValueError):
        FPSTracker(smoothing=0.0)
    with pytest.raises(ValueError):
        FPSTracker(smoothing=1.5)

    tracker = FPSTracker(smoothing=0.5)
    with patch("pose_pipeline.visualizer.time.perf_counter", side_effect=[1.0, 1.04, 10.0, 10.04]):
        assert tracker.tick() == 0.0
        fps1 = tracker.tick()
        assert fps1 == pytest.approx(25.0)
        # 8.96s stall (> 2.0s) should be ignored without tanking FPS
        assert tracker.tick() == pytest.approx(25.0)
        assert tracker.tick() == pytest.approx(25.0)


def test_draw_roi_box_and_offscreen_bounds() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    out = draw_roi_box(frame, (20, 20), (100, 100), label="ROI")
    assert out.shape == (200, 300, 3)
    assert out.sum() > 0

    # Completely off-screen ROI should leave frame untouched
    clean = np.zeros((200, 300, 3), dtype=np.uint8)
    draw_roi_box(clean, (400, 10), (50, 50), label="ROI")
    draw_roi_box(clean, (-100, 10), (50, 50), label="ROI")
    assert clean.sum() == 0

    same = draw_pose_landmarks(frame, None)
    assert same is frame
