"""Real OpenCV VideoWriter + MediaPipe PoseLandmarker integration tests."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from pose_pipeline.capture import StreamCaptureError, VideoCaptureStream
from pose_pipeline.config import DEFAULT_ROI, resolve_model_path
from pose_pipeline.pose_detector import PoseDetectionResult, PoseDetector
from pose_pipeline.preprocess import preprocess_frame


def _write_synthetic_video(path: Path, *, num_frames: int = 8, width: int = 320, height: int = 240) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    assert writer.isOpened(), "Failed to open OpenCV VideoWriter for synthetic test video"
    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (20 + i * 5, 40), (100 + i * 5, 180), (180, 210, 240), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_real_opencv_and_mediapipe_pipeline_end_to_end(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.mp4"
    _write_synthetic_video(video_path, num_frames=8)

    model_path = str(resolve_model_path("lite"))
    frames_processed = 0

    with (
        VideoCaptureStream(source=str(video_path), max_consecutive_failures=2, retry_delay_sec=0.0) as stream,
        PoseDetector(model_path=model_path, compute_angles=True) as detector,
    ):
        for idx, frame in enumerate(stream.frames()):
            prep = preprocess_frame(frame, target_width=320, roi=DEFAULT_ROI)
            result = detector.detect(prep.rgb_frame, timestamp_ms=(idx + 1) * 66)
            assert isinstance(result, PoseDetectionResult)
            assert isinstance(result.detected, bool)
            assert result.status_label in ("POSE DETECTED", "FACE ONLY (BODY NOT VISIBLE)", "NO POSE")
            frames_processed += 1

    assert frames_processed >= 6
    assert not stream.is_open


def test_real_invalid_video_and_model_paths(tmp_path: Path) -> None:
    missing_video = tmp_path / "missing.mp4"
    stream = VideoCaptureStream(source=str(missing_video))
    with pytest.raises(StreamCaptureError):
        stream.open()

    with pytest.raises(FileNotFoundError):
        PoseDetector(model_path=str(tmp_path / "missing_model.task"))
