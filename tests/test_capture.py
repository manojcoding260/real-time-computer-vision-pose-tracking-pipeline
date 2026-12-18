"""Deterministic unit tests for VideoCaptureStream using mocked cv2.VideoCapture."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pose_pipeline.capture import StreamCaptureError, VideoCaptureStream, discover_cameras


def test_capture_invalid_init_args() -> None:
    with pytest.raises(ValueError):
        VideoCaptureStream(max_consecutive_failures=0)
    with pytest.raises(ValueError):
        VideoCaptureStream(retry_delay_sec=-0.1)
    with pytest.raises(ValueError):
        VideoCaptureStream(max_reconnects=-1)


@patch("pose_pipeline.capture.cv2.VideoCapture")
def test_capture_open_failure_raises(mock_vc: MagicMock) -> None:
    cap = MagicMock()
    cap.isOpened.return_value = False
    mock_vc.return_value = cap

    stream = VideoCaptureStream(source=0)
    with pytest.raises(StreamCaptureError):
        stream.open()
    cap.release.assert_called_once()


@patch("pose_pipeline.capture.cv2.VideoCapture")
def test_capture_frames_yields_and_releases_on_eof(mock_vc: MagicMock) -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.side_effect = [(True, frame), (False, None)]
    mock_vc.return_value = cap

    stream = VideoCaptureStream(
        source="sample.mp4",
        max_consecutive_failures=1,
        retry_delay_sec=0.0,
    )
    with stream:
        frames = list(stream.frames())

    assert len(frames) == 1
    assert frames[0].shape == (120, 160, 3)
    assert not stream.is_open
    cap.release.assert_called()


def test_discover_cameras_with_qt_devices_and_empty() -> None:
    fake_devices = [
        SimpleNamespace(description=lambda: "Integrated Webcam"),
        SimpleNamespace(description=lambda: "USB Capture"),
    ]
    cams = discover_cameras(qt_devices=fake_devices)
    assert [(c.index, c.name) for c in cams] == [
        (0, "Integrated Webcam"),
        (1, "USB Capture"),
    ]

    assert discover_cameras(qt_devices=[], probe_opencv=False) == []
