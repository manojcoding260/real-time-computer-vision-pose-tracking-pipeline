"""Background pipeline worker thread, declarative exercise specs, and ROI compositing."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Literal

import numpy as np
from PySide6.QtCore import QThread, Signal

from pose_pipeline.audio import AudioAssistant
from pose_pipeline.capture import StreamCaptureError, VideoCaptureStream, _sanitize_source
from pose_pipeline.config import SUPPORTED_EXERCISES, PipelineConfig
from pose_pipeline.pose_detector import PoseDetector, RepCounterState
from pose_pipeline.preprocess import ROI, preprocess_frame
from pose_pipeline.visualizer import FPSTracker, draw_pose_landmarks, draw_roi_box

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExerciseSpec:
    """Declarative angle selection and hysteresis thresholds for an exercise."""

    joint_keys: tuple[str, str]
    aggregator: Literal["min", "mean"]
    down_threshold: float
    up_threshold: float


EXERCISE_SPECS: dict[str, ExerciseSpec] = {
    "squat": ExerciseSpec(
        joint_keys=("left_knee", "right_knee"),
        aggregator="mean",
        down_threshold=95.0,
        up_threshold=160.0,
    ),
    "curl": ExerciseSpec(
        joint_keys=("left_elbow", "right_elbow"),
        aggregator="min",
        down_threshold=55.0,
        up_threshold=155.0,
    ),
}


def paste_roi_clamped(
    output: np.ndarray,
    annotated: np.ndarray,
    roi_offset: tuple[int, int],
) -> None:
    """Composite `annotated` onto `output` safely clamping partial off-screen slices."""
    ox, oy = roi_offset
    rh, rw = annotated.shape[:2]
    dh, dw = output.shape[:2]
    if rh <= 0 or rw <= 0:
        return

    paste_x1 = max(0, ox)
    paste_y1 = max(0, oy)
    paste_x2 = min(dw, ox + rw)
    paste_y2 = min(dh, oy + rh)
    if paste_x2 <= paste_x1 or paste_y2 <= paste_y1:
        return

    src_x1 = paste_x1 - ox
    src_y1 = paste_y1 - oy
    src_x2 = src_x1 + (paste_x2 - paste_x1)
    src_y2 = src_y1 + (paste_y2 - paste_y1)
    output[paste_y1:paste_y2, paste_x1:paste_x2] = annotated[src_y1:src_y2, src_x1:src_x2]


class PipelineWorker(QThread):
    """Runs capture, MediaPipe inference, and ROI compositing off the UI thread."""

    frame_ready = Signal(np.ndarray, str, float, int, str, object)
    status_error = Signal(str)
    state_changed = Signal(str)

    def __init__(
        self,
        initial_config: PipelineConfig,
        *,
        audio: AudioAssistant | None = None,
    ) -> None:
        super().__init__()
        self._initial_config = initial_config
        self._audio = audio
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._ui_busy = threading.Event()

        # Runtime parameters owned by the worker loop; GUI thread writes only to _pending
        self._param_lock = threading.Lock()
        self._pending_exercise: str | None = None
        self._pending_width: int | None = None
        self._pending_roi: ROI | None = None
        self._pending_draw_roi: bool | None = None
        self._pending_reset_reps = False
        self._last_reps_snapshot = 0

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def mark_ui_done(self) -> None:
        """Clear backpressure flag after the GUI thread finishes rendering a frame."""
        self._ui_busy.clear()

    def pause(self) -> None:
        self._pause_event.clear()
        self.state_changed.emit("PAUSED")

    def resume(self) -> None:
        self._ui_busy.clear()
        self._pause_event.set()
        self.state_changed.emit("RUNNING")

    def request_reset_reps(self) -> None:
        with self._param_lock:
            self._pending_reset_reps = True

    def request_exercise(self, exercise: str) -> None:
        if exercise not in SUPPORTED_EXERCISES:
            raise ValueError(f"Unsupported exercise: {exercise!r}")
        with self._param_lock:
            self._pending_exercise = exercise

    def request_width(self, width: int) -> None:
        if width <= 0:
            raise ValueError(f"target_width must be positive, got {width}")
        with self._param_lock:
            self._pending_width = width

    def request_roi(self, roi: ROI) -> None:
        with self._param_lock:
            self._pending_roi = roi

    def request_draw_roi(self, enabled: bool) -> None:
        with self._param_lock:
            self._pending_draw_roi = enabled

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()

    def _drain_updates(
        self,
        exercise: str,
        target_width: int,
        roi: ROI,
        draw_roi: bool,
        rep_counter: RepCounterState,
    ) -> tuple[str, int, ROI, bool, RepCounterState]:
        """Apply pending parameter updates atomically inside the worker thread."""
        with self._param_lock:
            if self._pending_exercise is not None and self._pending_exercise != exercise:
                exercise = self._pending_exercise
                rep_counter = RepCounterState(exercise=exercise)
            self._pending_exercise = None

            if self._pending_width is not None:
                target_width = self._pending_width
                self._pending_width = None

            if self._pending_roi is not None:
                roi = self._pending_roi
                self._pending_roi = None

            if self._pending_draw_roi is not None:
                draw_roi = self._pending_draw_roi
                self._pending_draw_roi = None

            if self._pending_reset_reps:
                rep_counter.reps = 0
                rep_counter.stage = "UP"
                rep_counter.reset_hold_counters()
                self._pending_reset_reps = False

        return exercise, target_width, roi, draw_roi, rep_counter

    @staticmethod
    def _select_angle(angles: dict[str, float] | None, exercise: str) -> float | None:
        """Select joint angle for `exercise` using declarative `EXERCISE_SPECS`.

        For bicep curls (`aggregator='min'`), pick the minimum visible elbow angle so
        alternating-arm curls still reach peak flexion even when the opposite arm is extended.
        """
        if not angles:
            return None
        spec = EXERCISE_SPECS.get(exercise, EXERCISE_SPECS["squat"])
        vals = [angles[k] for k in spec.joint_keys if k in angles]
        if not vals:
            return None
        return min(vals) if spec.aggregator == "min" else sum(vals) / len(vals)

    @staticmethod
    def _exercise_thresholds(exercise: str) -> tuple[float, float]:
        """Return `(down_threshold, up_threshold)` in degrees for `RepCounterState.update`."""
        spec = EXERCISE_SPECS.get(exercise, EXERCISE_SPECS["squat"])
        return spec.down_threshold, spec.up_threshold

    @classmethod
    def _update_exercise_counters(
        cls,
        exercise: str,
        angles: dict[str, float] | None,
        primary_counter: RepCounterState,
        secondary_counter: RepCounterState,
    ) -> tuple[int, str, float | None]:
        """Advance exercise rep counters and return `(total_reps, stage, coaching_angle)`.

        Unilateral exercises (`curl`) update independent left and right
        `RepCounterState` instances so single-arm occlusion or holding one arm
        flexed never causes phantom or missed reps.
        """
        down_thresh, up_thresh = cls._exercise_thresholds(exercise)
        if exercise == "curl":
            left_angle = angles.get("left_elbow") if angles else None
            right_angle = angles.get("right_elbow") if angles else None
            primary_counter.update(
                left_angle, down_threshold=down_thresh, up_threshold=up_thresh
            )
            secondary_counter.update(
                right_angle, down_threshold=down_thresh, up_threshold=up_thresh
            )
            total_reps = primary_counter.reps + secondary_counter.reps
            stage = (
                "DOWN"
                if "DOWN" in (primary_counter.stage, secondary_counter.stage)
                else "UP"
            )
            coaching_angle = cls._select_angle(angles, exercise)
            return total_reps, stage, coaching_angle

        angle = cls._select_angle(angles, exercise)
        primary_counter.update(angle, down_threshold=down_thresh, up_threshold=up_thresh)
        return primary_counter.reps, primary_counter.stage, angle

    def run(self) -> None:
        cfg = self._initial_config
        exercise = cfg.exercise
        target_width = cfg.target_width
        roi = cfg.roi
        draw_roi = cfg.draw_roi
        rep_counter = RepCounterState(exercise=exercise)
        secondary_counter = RepCounterState(exercise=exercise)

        fps_tracker = FPSTracker(smoothing=0.15)
        start_time = time.perf_counter()
        last_ts = -1
        self._ui_busy.clear()

        try:
            model_path = str(cfg.resolved_model_path(auto_download=True))
            safe_source = _sanitize_source(cfg.source)
            logger.info("Worker starting: source=%r model=%r", safe_source, cfg.model)
            self.state_changed.emit("RUNNING")
            with (
                VideoCaptureStream(
                    source=cfg.source,
                    reconnect=cfg.reconnect,
                    stop_event=self._stop_event,
                    loop=cfg.loop_video,
                ) as stream,
                PoseDetector(
                    model_path=model_path,
                    min_detection_confidence=cfg.min_detection_confidence,
                    min_tracking_confidence=cfg.min_tracking_confidence,
                    compute_angles=True,
                ) as detector,
            ):
                for frame in stream.frames():
                    if self._stop_event.is_set():
                        break

                    while self.is_paused and not self._stop_event.is_set():
                        self._pause_event.wait(timeout=0.1)
                    if self._stop_event.is_set():
                        break

                    prev_exercise = exercise
                    with self._param_lock:
                        reset_secondary = self._pending_reset_reps
                    exercise, target_width, roi, draw_roi, rep_counter = self._drain_updates(
                        exercise, target_width, roi, draw_roi, rep_counter
                    )
                    if exercise != prev_exercise or reset_secondary:
                        secondary_counter = RepCounterState(exercise=exercise)

                    prep = preprocess_frame(frame, target_width=target_width, roi=roi)
                    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                    if elapsed_ms <= last_ts:
                        elapsed_ms = last_ts + 1
                    last_ts = elapsed_ms

                    det = detector.detect(prep.rgb_frame, timestamp_ms=elapsed_ms)
                    fps = fps_tracker.tick()

                    output = prep.display_frame.copy()
                    ox, oy = prep.roi_offset
                    rh, rw = prep.roi_frame.shape[:2]

                    if det.detected and det.raw_landmarks and rh > 0 and rw > 0:
                        annotated = prep.roi_frame.copy()
                        draw_pose_landmarks(annotated, det.raw_landmarks)
                        paste_roi_clamped(output, annotated, (ox, oy))

                    if draw_roi:
                        draw_roi_box(output, (ox, oy), (rw, rh), color=(255, 214, 10), thickness=1)

                    visible_angles = det.angles_deg if det.body_visible else None
                    total_reps, stage, coaching_angle = self._update_exercise_counters(
                        exercise, visible_angles, rep_counter, secondary_counter
                    )
                    down_thresh, up_thresh = self._exercise_thresholds(exercise)
                    self._last_reps_snapshot = total_reps

                    if self._audio is not None:
                        self._audio.notify_status(det.status_label)
                        self._audio.notify_rep_state(total_reps, stage)
                        self._audio.notify_form_depth(
                            coaching_angle,
                            stage,
                            down_threshold=down_thresh,
                            up_threshold=up_thresh,
                        )

                    if not self._ui_busy.is_set():
                        self._ui_busy.set()
                        self.frame_ready.emit(
                            output,
                            det.status_label,
                            fps,
                            total_reps,
                            stage,
                            visible_angles,
                        )
        except StreamCaptureError as exc:
            safe_source = _sanitize_source(cfg.source)
            logger.warning("Stream capture failure for source %r: %s", safe_source, exc)
            self.status_error.emit(f"Unable to open video source ({safe_source!r}).")
        except (FileNotFoundError, ValueError, OSError) as exc:
            logger.error("Model unavailable or failed to download: %s", exc)
            self.status_error.emit(
                "Pose model missing or offline. Run: python -m pose_pipeline.model_downloader --all"
            )
        except Exception:  # noqa: BLE001
            logger.exception("Unexpected PipelineWorker failure")
            self.status_error.emit("Unexpected pipeline error. Check logs for details.")
        finally:
            self.state_changed.emit("STOPPED")
