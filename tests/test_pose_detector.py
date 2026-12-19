"""Tests for PoseDetector initialization, detection handling, and cleanup."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pose_pipeline.config import resolve_model_path
from pose_pipeline.pose_detector import PoseDetector


def test_pose_detector_missing_model_raises() -> None:
    with pytest.raises(FileNotFoundError):
        PoseDetector(model_path="does_not_exist.task")


@patch("pose_pipeline.pose_detector.PoseLandmarker.create_from_options")
def test_pose_detector_handles_no_pose_and_cleanup(mock_create: MagicMock) -> None:
    mock_landmarker = MagicMock()
    mock_landmarker.detect_for_video.return_value = SimpleNamespace(pose_landmarks=[])
    mock_create.return_value = mock_landmarker

    model_path = str(resolve_model_path("lite"))
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)

    with PoseDetector(model_path=model_path) as detector:
        result = detector.detect(rgb, timestamp_ms=10)
        assert not result.detected
        assert not result.body_visible
        assert result.status_label == "NO POSE"

    # Calling close() a second time must be idempotent
    detector.close()
    mock_landmarker.close.assert_called_once()

    with pytest.raises(RuntimeError):
        detector.detect(rgb, timestamp_ms=20)


@patch("pose_pipeline.pose_detector.PoseLandmarker.create_from_options")
def test_pose_detector_body_visible_when_compute_angles_false(mock_create: MagicMock) -> None:
    # Only left_knee is reliable; shoulders are low confidence and compute_angles=False
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.1, presence=0.1) for _ in range(33)]
    landmarks[25] = SimpleNamespace(x=0.5, y=0.6, z=0.0, visibility=0.95, presence=0.95)  # left_knee

    mock_landmarker = MagicMock()
    mock_landmarker.detect_for_video.return_value = SimpleNamespace(pose_landmarks=[landmarks])
    mock_create.return_value = mock_landmarker

    model_path = str(resolve_model_path("lite"))
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)

    with PoseDetector(model_path=model_path, compute_angles=False) as detector:
        result = detector.detect(rgb, timestamp_ms=10)
        assert result.detected
        assert result.body_visible
        assert result.status_label == "POSE DETECTED"
        assert result.angles_deg is None


@patch("pose_pipeline.pose_detector.PoseLandmarker.create_from_options")
def test_pose_detector_prefers_3d_world_landmarks_over_foreshortened_2d(
    mock_create: MagicMock,
) -> None:
    # Normalized 2D landmarks look nearly straight (180 deg) due to oblique foreshortening,
    # while metric 3D pose_world_landmarks form an exact 90-degree elbow bend.
    norm_lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.1, presence=0.1) for _ in range(33)]
    norm_lms[11] = SimpleNamespace(x=0.5, y=0.2, z=0.0, visibility=0.95, presence=0.95)  # left_shoulder
    norm_lms[13] = SimpleNamespace(x=0.5, y=0.4, z=0.0, visibility=0.95, presence=0.95)  # left_elbow
    norm_lms[15] = SimpleNamespace(x=0.5, y=0.6, z=0.0, visibility=0.95, presence=0.95)  # left_wrist

    world_lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    world_lms[11] = SimpleNamespace(x=0.0, y=0.3, z=0.0, visibility=0.95, presence=0.95)
    world_lms[13] = SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95)
    world_lms[15] = SimpleNamespace(x=0.0, y=0.0, z=0.3, visibility=0.95, presence=0.95)

    mock_landmarker = MagicMock()
    mock_landmarker.detect_for_video.return_value = SimpleNamespace(
        pose_landmarks=[norm_lms],
        pose_world_landmarks=[world_lms],
    )
    mock_create.return_value = mock_landmarker

    model_path = str(resolve_model_path("lite"))
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)

    with PoseDetector(model_path=model_path) as detector:
        res_3d = detector.detect(rgb, timestamp_ms=10)
        assert res_3d.angles_deg is not None
        assert res_3d.angles_deg["left_elbow"] == pytest.approx(90.0)

        # Fallback to 2D when pose_world_landmarks is absent
        mock_landmarker.detect_for_video.return_value = SimpleNamespace(
            pose_landmarks=[norm_lms],
            pose_world_landmarks=[],
        )
        res_2d = detector.detect(rgb, timestamp_ms=20)
        assert res_2d.angles_deg is not None
        assert res_2d.angles_deg["left_elbow"] == pytest.approx(180.0)
