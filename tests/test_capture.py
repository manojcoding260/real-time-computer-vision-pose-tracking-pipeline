"""Deterministic unit tests for VideoCaptureStream using mocked cv2.VideoCapture."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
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


@patch("pose_pipeline.capture.time.sleep")
@patch("pose_pipeline.capture.cv2.VideoCapture")
def test_capture_frames_single_open_and_immediate_local_eof(
    mock_vc: MagicMock, mock_sleep: MagicMock
) -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.side_effect = [(True, frame), (False, None)]
    mock_vc.return_value = cap

    stream = VideoCaptureStream(
        source="sample.mp4",
        max_consecutive_failures=15,
        retry_delay_sec=0.05,
    )
    with stream:
        frames = list(stream.frames())

    assert len(frames) == 1
    assert frames[0].shape == (120, 160, 3)
    assert not stream.is_open
    # Opened only once inside context manager + frames(), and EOF did not sleep
    mock_vc.assert_called_once_with("sample.mp4")
    mock_sleep.assert_not_called()
    cap.release.assert_called()


@patch("pose_pipeline.capture.cv2.VideoCapture")
def test_capture_reconnect_resets_after_valid_frame_and_stop_event(mock_vc: MagicMock) -> None:
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.return_value = (True, frame)
    mock_vc.return_value = cap

    stop_event = threading.Event()
    stream = VideoCaptureStream(
        source=0,
        reconnect=True,
        max_reconnects=2,
        retry_delay_sec=0.0,
        stop_event=stop_event,
    )
    stream._reconnect_count = 2
    out = stream.read()
    assert out is not None
    assert stream._reconnect_count == 0

    stop_event.set()
    assert stream.read() is None
    stream.release()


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


@patch("pose_pipeline.capture.cv2.VideoCapture")
def test_capture_loop_video_rewinds_on_eof(mock_vc: MagicMock) -> None:
    frame1 = np.zeros((60, 80, 3), dtype=np.uint8)
    frame2 = np.ones((60, 80, 3), dtype=np.uint8)
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.side_effect = [(True, frame1), (False, None), (True, frame2)]
    mock_vc.return_value = cap

    stream = VideoCaptureStream(source="workout.mp4", loop=True, retry_delay_sec=0.0)
    with stream:
        assert stream.read() is frame1
        assert stream.read() is frame2

    cap.set.assert_any_call(cv2.CAP_PROP_POS_FRAMES, 0.0)
