"""Pose landmark detection, visibility-gated angle math, and exercise rep counting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
import numpy as np

POSE_LANDMARK_INDEX: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

JOINT_TRIPLETS: dict[str, tuple[str, str, str]] = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
}


@dataclass
class PoseDetectionResult:
    """Structured output from a single pose inference pass."""

    detected: bool
    body_visible: bool
    raw_landmarks: list[Any]
    # Shape: (33, 5) -> [x_norm, y_norm, z_norm, visibility, presence]
    landmarks_norm: np.ndarray | None = None
    angles_deg: dict[str, float] | None = None
    status_label: str = "NO POSE"


@dataclass
class RepCounterState:
    """Hysteresis and frame-debounce state machine for exercise repetition counting."""

    exercise: str = "squat"
    reps: int = 0
    stage: str = "UP"
    current_angle: float | None = None
    _down_frames: int = field(default=0, repr=False)
    _up_frames: int = field(default=0, repr=False)

    def reset_hold_counters(self) -> None:
        """Clear consecutive frame counters when angle data is unavailable or neutral."""
        self._down_frames = 0
        self._up_frames = 0

    def update(
        self,
        angle_deg: float | None,
        *,
        down_threshold: float = 95.0,
        up_threshold: float = 160.0,
        min_hold_frames: int = 2,
    ) -> dict[str, object]:
        """Advance exercise stage and repetition count from a joint angle in degrees.

        Passing `None` resets hold counters and marks the current frame as inactive
        so occluded or out-of-frame joints do not trigger false transitions.
        """
        if min_hold_frames < 1:
            raise ValueError("min_hold_frames must be at least 1.")

        if angle_deg is None:
            self.reset_hold_counters()
            self.current_angle = None
            return {
                "exercise": self.exercise,
                "reps": self.reps,
                "stage": self.stage,
                "angle": None,
                "active": False,
            }

        self.current_angle = angle_deg

        if angle_deg < down_threshold:
            self._down_frames += 1
            self._up_frames = 0
            if self._down_frames >= min_hold_frames and self.stage == "UP":
                self.stage = "DOWN"
        elif angle_deg > up_threshold:
            self._up_frames += 1
            self._down_frames = 0
            if self._up_frames >= min_hold_frames and self.stage == "DOWN":
                self.stage = "UP"
                self.reps += 1
        else:
            self.reset_hold_counters()

        return {
            "exercise": self.exercise,
            "reps": self.reps,
            "stage": self.stage,
            "angle": round(angle_deg, 1),
            "active": True,
        }


def compute_angle_deg(
    point_a: np.ndarray,
    point_b: np.ndarray,
    point_c: np.ndarray,
) -> float:
    """Compute the planar or 3D angle (in degrees, 0–180) at vertex `point_b`."""
    ba = np.asarray(point_a, dtype=np.float64) - np.asarray(point_b, dtype=np.float64)
    bc = np.asarray(point_c, dtype=np.float64) - np.asarray(point_b, dtype=np.float64)

    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0

    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def landmarks_to_array(pose_landmarks: list[Any]) -> np.ndarray:
    """Convert normalized pose landmarks into an `(N, 5)` float64 array.

    Columns: `[x_norm, y_norm, z_norm, visibility, presence]`.
    """
    rows = [
        [
            float(lm.x),
            float(lm.y),
            float(lm.z),
            float(lm.visibility if getattr(lm, "visibility", None) is not None else 1.0),
            float(lm.presence if getattr(lm, "presence", None) is not None else 1.0),
        ]
        for lm in pose_landmarks
    ]
    return np.asarray(rows, dtype=np.float64)


def landmarks_to_pixel_coords(
    landmarks_norm: np.ndarray,
    frame_width: int,
    frame_height: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> np.ndarray:
    """Map normalized `(x, y)` coordinates to full-frame pixel coordinates `(N, 2)`."""
    pts = np.empty((landmarks_norm.shape[0], 2), dtype=np.float64)
    pts[:, 0] = landmarks_norm[:, 0] * frame_width + offset_x
    pts[:, 1] = landmarks_norm[:, 1] * frame_height + offset_y
    return pts


def _is_landmark_reliable(
    lm_row: np.ndarray,
    *,
    min_confidence: float = 0.65,
    require_in_frame: bool = True,
) -> bool:
    """Return True if a single landmark row meets confidence and ROI bounds."""
    x, y, _, visibility, presence = lm_row
    if min(visibility, presence) < min_confidence:
        return False
    if require_in_frame and not (-0.05 <= x <= 1.05 and -0.05 <= y <= 1.05):
        return False
    return True


def compute_visible_angles(
    landmarks_norm: np.ndarray,
    *,
    min_confidence: float = 0.65,
    use_3d: bool = False,
    frame_size: tuple[int, int] | None = None,
    world_landmarks: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute joint angles only when all three joints in a triplet are reliable.

    When `world_landmarks` (`(N, >=3)` in metric 3D space) is provided, 3D angles
    are computed from it to eliminate oblique-camera perspective foreshortening,
    while visibility/presence and in-frame gating still use `landmarks_norm`.
    Otherwise, when `use_3d=False` and `frame_size=(width, height)` is provided,
    normalized 2D `(x, y)` coordinates are scaled into pixel space.
    """
    if world_landmarks is not None and world_landmarks.shape[0] >= landmarks_norm.shape[0]:
        coords = world_landmarks[:, :3].astype(np.float64, copy=False)
    else:
        cols = [0, 1, 2] if use_3d else [0, 1]
        coords = landmarks_norm[:, cols].astype(np.float64, copy=True)
        if not use_3d and frame_size is not None:
            frame_w, frame_h = frame_size
            if frame_w > 0 and frame_h > 0:
                coords[:, 0] *= float(frame_w)
                coords[:, 1] *= float(frame_h)

    angles: dict[str, float] = {}

    for joint_name, (a_name, b_name, c_name) in JOINT_TRIPLETS.items():
        ia = POSE_LANDMARK_INDEX[a_name]
        ib = POSE_LANDMARK_INDEX[b_name]
        ic = POSE_LANDMARK_INDEX[c_name]

        if (
            _is_landmark_reliable(landmarks_norm[ia], min_confidence=min_confidence)
            and _is_landmark_reliable(landmarks_norm[ib], min_confidence=min_confidence)
            and _is_landmark_reliable(landmarks_norm[ic], min_confidence=min_confidence)
        ):
            angles[joint_name] = compute_angle_deg(coords[ia], coords[ib], coords[ic])

    return angles


class PoseDetector:
    """MediaPipe `PoseLandmarker` wrapper configured for `RunningMode.VIDEO`."""

    def __init__(
        self,
        model_path: str = "pose_landmarker_full.task",
        *,
        num_poses: int = 1,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
        min_joint_confidence: float = 0.65,
        compute_angles: bool = True,
        use_3d_angles: bool = False,
    ) -> None:
        if num_poses < 1:
            raise ValueError("num_poses must be at least 1.")
        if not (0.0 <= min_joint_confidence <= 1.0):
            raise ValueError("min_joint_confidence must be in [0.0, 1.0].")

        self.model_path = model_path
        self.min_joint_confidence = min_joint_confidence
        self.compute_angles = compute_angles
        self.use_3d_angles = use_3d_angles

        base_options = BaseOptions(model_asset_path=model_path)
        options = PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker: PoseLandmarker | None = PoseLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> PoseDetectionResult:
        """Run pose inference on an `HxWx3` uint8 RGB frame with monotonic `timestamp_ms`."""
        if self._landmarker is None:
            raise RuntimeError("PoseDetector has been closed.")
        if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {rgb_frame.shape}")

        contiguous_rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        detection = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not detection.pose_landmarks:
            return PoseDetectionResult(
                detected=False,
                body_visible=False,
                raw_landmarks=[],
                landmarks_norm=None,
                angles_deg=None,
                status_label="NO POSE",
            )

        primary_landmarks = detection.pose_landmarks[0]
        lm_array = landmarks_to_array(primary_landmarks)

        body_landmark_names = (
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        )
        body_visible = any(
            _is_landmark_reliable(
                lm_array[POSE_LANDMARK_INDEX[name]],
                min_confidence=self.min_joint_confidence,
            )
            for name in body_landmark_names
        )

        raw_world = getattr(detection, "pose_world_landmarks", None)
        world_array = (
            landmarks_to_array(raw_world[0])
            if raw_world
            else None
        )
        frame_size = None if self.use_3d_angles else (rgb_frame.shape[1], rgb_frame.shape[0])
        angles = (
            compute_visible_angles(
                lm_array,
                min_confidence=self.min_joint_confidence,
                use_3d=self.use_3d_angles,
                frame_size=frame_size,
                world_landmarks=world_array,
            )
            if self.compute_angles
            else {}
        )

        status = "POSE DETECTED" if body_visible else "FACE ONLY (STEP BACK)"

        return PoseDetectionResult(
            detected=True,
            body_visible=body_visible,
            raw_landmarks=detection.pose_landmarks,
            landmarks_norm=lm_array,
            angles_deg=angles or None,
            status_label=status,
        )

    def close(self) -> None:
        """Release underlying MediaPipe landmarker resources idempotently."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None

    def __enter__(self) -> PoseDetector:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()