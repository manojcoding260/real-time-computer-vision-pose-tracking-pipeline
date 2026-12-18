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
