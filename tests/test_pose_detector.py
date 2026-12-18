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

    mock_landmarker.close.assert_called_once()
