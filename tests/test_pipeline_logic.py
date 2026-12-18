"""Unit tests for preprocessing, visibility-gated joint angles, and rep counting."""

import numpy as np
import pytest

from pose_pipeline.pose_detector import (
    POSE_LANDMARK_INDEX,
    RepCounterState,
    compute_angle_deg,
    compute_visible_angles,
    landmarks_to_pixel_coords,
)
from pose_pipeline.preprocess import ROI, crop_roi, resize_frame



def test_compute_angle_deg_right_and_straight() -> None:
    assert compute_angle_deg(
        np.array([1.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 1.0]),
    ) == pytest.approx(90.0)

    assert compute_angle_deg(
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([2.0, 0.0]),
    ) == pytest.approx(180.0)


def test_compute_visible_angles_ignores_low_visibility_body_joints() -> None:
    # Simulate face-only frame where body joints have low visibility (0.1)
    lm = np.zeros((33, 5), dtype=np.float64)
    lm[:, :2] = 0.5
    lm[:, 3] = 0.1  # visibility
    lm[:, 4] = 0.1  # presence

    # Even if nose is highly visible, no joint angles should be returned
    lm[POSE_LANDMARK_INDEX["nose"], 3:] = 0.99
    assert compute_visible_angles(lm, min_confidence=0.65) == {}


def test_compute_visible_angles_returns_knee_angle_when_visible() -> None:
    lm = np.zeros((33, 5), dtype=np.float64)
    lm[:, 3:] = 0.1

    hip = POSE_LANDMARK_INDEX["left_hip"]
    knee = POSE_LANDMARK_INDEX["left_knee"]
    ankle = POSE_LANDMARK_INDEX["left_ankle"]

    lm[hip] = [0.5, 0.2, 0.0, 0.95, 0.95]
    lm[knee] = [0.5, 0.5, 0.0, 0.95, 0.95]
    lm[ankle] = [0.8, 0.5, 0.0, 0.95, 0.95]

    angles = compute_visible_angles(lm, min_confidence=0.65)
    assert "left_knee" in angles
    assert angles["left_knee"] == pytest.approx(90.0)
    assert "left_elbow" not in angles


def test_rep_counter_ignores_none_and_counts_valid_squat() -> None:
    counter = RepCounterState(exercise="squat")

    # Occluded frames should not change stage or reps
    assert counter.update(None)["reps"] == 0

    # Down phase (requires min_hold_frames=2)
    counter.update(85.0)
    assert counter.stage == "UP"
    counter.update(82.0)
    assert counter.stage == "DOWN"

    # Up phase (requires min_hold_frames=2)
    counter.update(170.0)
    assert counter.reps == 0
    res = counter.update(172.0)
    assert counter.stage == "UP"
    assert res["reps"] == 1


def test_resize_and_crop_roi_with_offset() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    resized = resize_frame(frame, target_width=320)
    assert resized.shape == (240, 320, 3)

    cropped, (ox, oy) = crop_roi(resized, ROI(0.25, 0.25, 0.75, 0.75))
    assert (ox, oy) == (80, 60)
    assert cropped.shape == (120, 160, 3)

    norm = np.array([[0.5, 0.5, 0.0, 0.99, 0.99]], dtype=np.float64)
    pts = landmarks_to_pixel_coords(norm, frame_width=160, frame_height=120, offset_x=ox, offset_y=oy)
    assert pts[0, 0] == pytest.approx(160.0)
    assert pts[0, 1] == pytest.approx(120.0)


def test_compute_visible_angles_non_square_aspect_ratio() -> None:
    # On a 1600x400 (4:1) frame, a 90-degree angle in pixel space along a diagonal
    # is distorted if normalized coordinates are not scaled by frame_size.
    lm = np.zeros((33, 5), dtype=np.float64)
    lm[:, 3:] = 0.1

    shoulder = POSE_LANDMARK_INDEX["left_shoulder"]
    elbow = POSE_LANDMARK_INDEX["left_elbow"]
    wrist = POSE_LANDMARK_INDEX["left_wrist"]

    # Pixel coords in 1600x400:
    # shoulder=(400, 100), elbow=(500, 200), wrist=(600, 100) -> exact 90 deg V-shape
    lm[shoulder] = [400 / 1600.0, 100 / 400.0, 0.0, 0.95, 0.95]
    lm[elbow] = [500 / 1600.0, 200 / 400.0, 0.0, 0.95, 0.95]
    lm[wrist] = [600 / 1600.0, 100 / 400.0, 0.0, 0.95, 0.95]

    unscaled = compute_visible_angles(lm, min_confidence=0.65)
    assert unscaled["left_elbow"] != pytest.approx(90.0, abs=1.0)

    scaled = compute_visible_angles(lm, min_confidence=0.65, frame_size=(1600, 400))
    assert scaled["left_elbow"] == pytest.approx(90.0)