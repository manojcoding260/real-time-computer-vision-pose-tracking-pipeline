"""Real-Time Computer Vision & Pose Tracking Pipeline package."""

from pose_pipeline.audio_assistant import AudioAssistant
from pose_pipeline.capture import StreamCaptureError, VideoCaptureStream
from pose_pipeline.config import PipelineConfig, resolve_model_path
from pose_pipeline.pose_detector import PoseDetectionResult, PoseDetector, RepCounterState
from pose_pipeline.preprocess import ROI, PreprocessResult, preprocess_frame
from pose_pipeline.visualizer import FPSTracker

__all__ = [
    "AudioAssistant",
    "FPSTracker",
    "PipelineConfig",
    "PoseDetectionResult",
    "PoseDetector",
    "PreprocessResult",
    "ROI",
    "RepCounterState",
    "StreamCaptureError",
    "VideoCaptureStream",
    "preprocess_frame",
    "resolve_model_path",
]