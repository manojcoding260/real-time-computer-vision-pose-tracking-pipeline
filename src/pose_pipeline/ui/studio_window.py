"""Apple-inspired PySide6 desktop shell for the Pose Tracking Pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pose_pipeline.capture import StreamCaptureError, VideoCaptureStream, discover_cameras
from pose_pipeline.config import (
    DEFAULT_ROI,
    MODEL_PRESETS,
    SUPPORTED_EXERCISES,
    SUPPORTED_WIDTHS,
    PipelineConfig,
)
from pose_pipeline.pose_detector import PoseDetector, RepCounterState
from pose_pipeline.preprocess import ROI, preprocess_frame
from pose_pipeline.visualizer import FPSTracker, draw_pose_landmarks, draw_roi_box

logger = logging.getLogger(__name__)

_UI_FONT_FAMILIES: list[str] = ["Segoe UI", "Inter", "Helvetica Neue", "Arial"]


def _ui_font(point_size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Create a cross-platform sans-serif font with reliable fallbacks."""
    font = QFont()
    font.setFamilies(_UI_FONT_FAMILIES)
    font.setPointSize(point_size)
    font.setWeight(weight)
    return font


class PipelineWorker(QThread):
    """Runs capture, MediaPipe inference, and ROI compositing off the UI thread."""

    frame_ready = Signal(np.ndarray, str, float, int, str, object)
    status_error = Signal(str)
    state_changed = Signal(str)

    def __init__(self, initial_config: PipelineConfig) -> None:
        super().__init__()
        self._initial_config = initial_config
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
        """Select joint angle for the active exercise.

        For bicep curls, take the minimum visible elbow angle so alternating-arm
        curls still reach the flexed peak threshold even when the opposite arm
        remains extended. For squats, average visible bilateral knee angles.
        """
        if not angles:
            return None
        if exercise == "curl":
            vals = [angles[k] for k in ("left_elbow", "right_elbow") if k in angles]
            return min(vals) if vals else None
        vals = [angles[k] for k in ("left_knee", "right_knee") if k in angles]
        return sum(vals) / len(vals) if vals else None

    @staticmethod
    def _exercise_thresholds(exercise: str) -> tuple[float, float]:
        """Return (down_threshold, up_threshold) in degrees for `RepCounterState.update`."""
        if exercise == "curl":
            return 55.0, 155.0
        return 95.0, 160.0

    def run(self) -> None:
        cfg = self._initial_config
        exercise = cfg.exercise
        target_width = cfg.target_width
        roi = cfg.roi
        draw_roi = cfg.draw_roi
        rep_counter = RepCounterState(exercise=exercise)

        fps_tracker = FPSTracker(smoothing=0.15)
        start_time = time.perf_counter()
        last_ts = -1
        self._ui_busy.clear()

        try:
            model_path = str(cfg.resolved_model_path())
            logger.info("Worker starting: source=%r model=%r", cfg.source, cfg.model)
            self.state_changed.emit("RUNNING")
            with (
                VideoCaptureStream(
                    source=cfg.source,
                    reconnect=cfg.reconnect,
                    stop_event=self._stop_event,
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

                    exercise, target_width, roi, draw_roi, rep_counter = self._drain_updates(
                        exercise, target_width, roi, draw_roi, rep_counter
                    )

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
                        dh, dw = output.shape[:2]
                        paste_x1 = max(0, ox)
                        paste_y1 = max(0, oy)
                        paste_x2 = min(dw, ox + rw)
                        paste_y2 = min(dh, oy + rh)
                        if paste_x2 > paste_x1 and paste_y2 > paste_y1:
                            src_x1 = paste_x1 - ox
                            src_y1 = paste_y1 - oy
                            src_x2 = src_x1 + (paste_x2 - paste_x1)
                            src_y2 = src_y1 + (paste_y2 - paste_y1)
                            output[paste_y1:paste_y2, paste_x1:paste_x2] = annotated[
                                src_y1:src_y2, src_x1:src_x2
                            ]

                    if draw_roi:
                        draw_roi_box(output, (ox, oy), (rw, rh), color=(255, 214, 10), thickness=1)

                    angle = self._select_angle(det.angles_deg if det.body_visible else None, exercise)
                    down_thresh, up_thresh = self._exercise_thresholds(exercise)
                    rep_counter.update(
                        angle,
                        down_threshold=down_thresh,
                        up_threshold=up_thresh,
                    )

                    if not self._ui_busy.is_set():
                        self._ui_busy.set()
                        self.frame_ready.emit(
                            output,
                            det.status_label,
                            fps,
                            rep_counter.reps,
                            rep_counter.stage,
                            det.angles_deg if det.body_visible else None,
                        )
        except StreamCaptureError as exc:
            logger.warning("Stream capture failure for source %r: %s", cfg.source, exc)
            self.status_error.emit(f"Unable to open video source ({cfg.source!r}).")
        except FileNotFoundError as exc:
            logger.error("Missing model or resource: %s", exc)
            self.status_error.emit("Pose model file is missing.")
        except Exception:  # noqa: BLE001
            logger.exception("Unexpected PipelineWorker failure")
            self.status_error.emit("Unexpected pipeline error. Check logs for details.")
        finally:
            self.state_changed.emit("STOPPED")


class GlassCard(QFrame):
    """Translucent card container."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            """
            GlassCard {
                background-color: rgba(24, 27, 33, 0.82);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 16px;
            }
            """
        )


class PoseStudioWindow(QMainWindow):
    """Main desktop window with persistent settings, source selection, ROI editor, and telemetry."""

    def __init__(
        self,
        *,
        settings: QSettings | None = None,
        auto_start: bool = True,
    ) -> None:
        super().__init__()
        self.settings = settings or QSettings("PoseStudio", "PosePipeline")
        self.config = self._load_config()
        self.worker: PipelineWorker | None = None

        self.setWindowTitle("Pose Studio")
        self.setMinimumSize(820, 620)
        self.resize(1200, 760)
        self.setFont(_ui_font(10))
        self.setStyleSheet("background-color: #0B0D10; color: #F5F7FA;")

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        # Video canvas
        self.video_label = QLabel("Initializing video pipeline...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(1, 1)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video_label.setStyleSheet(
            "background-color: #11141A; border-radius: 18px; border: 1px solid rgba(255,255,255,0.08);"
        )
        root_layout.addWidget(self.video_label, stretch=3)

        # Right inspector panel
        inspector = GlassCard()
        inspector.setFixedWidth(316)
        side = QVBoxLayout(inspector)
        side.setContentsMargins(18, 18, 18, 18)
        side.setSpacing(8)

        title = QLabel("Telemetry")
        title.setFont(_ui_font(16, QFont.Weight.DemiBold))
        side.addWidget(title)

        self.status_pill = QLabel("WAITING")
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_pill.setStyleSheet(
            "padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,0.08); font-weight: 600;"
        )
        side.addWidget(self.status_pill)

        self.rep_value = QLabel("0")
        self.rep_value.setFont(_ui_font(38, QFont.Weight.Bold))
        self.rep_label = QLabel("COMPLETED REPS")
        self.rep_label.setStyleSheet("color: #8E95A2; font-size: 11px; letter-spacing: 1px;")
        side.addWidget(self.rep_value)
        side.addWidget(self.rep_label)

        self.fps_label = QLabel("FPS: --")
        self.angles_label = QLabel("Joints: Waiting for ROI")
        self.angles_label.setWordWrap(True)
        self.angles_label.setStyleSheet("color: #C7D0DC; font-size: 12px;")
        side.addWidget(self.fps_label)
        side.addWidget(self.angles_label)

        side.addStretch(1)

        # Input Source Controls
        side.addWidget(QLabel("Input Source"))
        source_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        source_row.addWidget(self.camera_combo, stretch=1)

        self.refresh_cam_btn = QPushButton("Refresh")
        self.refresh_cam_btn.clicked.connect(self.refresh_cameras)
        source_row.addWidget(self.refresh_cam_btn)

        self.open_video_btn = QPushButton("Video...")
        self.open_video_btn.clicked.connect(self._on_open_video)
        source_row.addWidget(self.open_video_btn)
        side.addLayout(source_row)

        self.source_label = QLabel(self._format_source_label(self.config.source))
        self.source_label.setStyleSheet("color: #8E95A2; font-size: 11px;")
        self.source_label.setWordWrap(True)
        side.addWidget(self.source_label)

        # Model, Exercise, Width
        side.addWidget(QLabel("Pose Model"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(MODEL_PRESETS.keys()))
        self.model_combo.setCurrentText(self.config.model if self.config.model in MODEL_PRESETS else "lite")
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        side.addWidget(self.model_combo)

        row_ew = QHBoxLayout()
        col_e = QVBoxLayout()
        col_e.addWidget(QLabel("Exercise"))
        self.exercise_combo = QComboBox()
        self.exercise_combo.addItems(list(SUPPORTED_EXERCISES))
        self.exercise_combo.setCurrentText(self.config.exercise)
        self.exercise_combo.currentTextChanged.connect(self._on_exercise_changed)
        col_e.addWidget(self.exercise_combo)

        col_w = QVBoxLayout()
        col_w.addWidget(QLabel("Width"))
        self.width_combo = QComboBox()
        self.width_combo.addItems([str(w) for w in SUPPORTED_WIDTHS])
        self.width_combo.setCurrentText(str(self.config.target_width))
        self.width_combo.currentTextChanged.connect(self._on_width_changed)
        col_w.addWidget(self.width_combo)
        row_ew.addLayout(col_e)
        row_ew.addLayout(col_w)
        side.addLayout(row_ew)

        # ROI Editor
        roi_header = QHBoxLayout()
        roi_header.addWidget(QLabel("ROI Bounds (0.0 - 1.0)"))
        self.reset_roi_btn = QPushButton("Reset ROI")
        self.reset_roi_btn.clicked.connect(self._on_reset_roi)
        roi_header.addWidget(self.reset_roi_btn)
        side.addLayout(roi_header)

        roi_grid = QGridLayout()
        self.roi_x1_spin = self._make_roi_spinbox(self.config.roi.x1)
        self.roi_y1_spin = self._make_roi_spinbox(self.config.roi.y1)
        self.roi_x2_spin = self._make_roi_spinbox(self.config.roi.x2)
        self.roi_y2_spin = self._make_roi_spinbox(self.config.roi.y2)
        roi_grid.addWidget(QLabel("L"), 0, 0)
        roi_grid.addWidget(self.roi_x1_spin, 0, 1)
        roi_grid.addWidget(QLabel("T"), 0, 2)
        roi_grid.addWidget(self.roi_y1_spin, 0, 3)
        roi_grid.addWidget(QLabel("R"), 1, 0)
        roi_grid.addWidget(self.roi_x2_spin, 1, 1)
        roi_grid.addWidget(QLabel("B"), 1, 2)
        roi_grid.addWidget(self.roi_y2_spin, 1, 3)
        side.addLayout(roi_grid)

        # Transport & Action Controls
        transport_row = QHBoxLayout()
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self._on_toggle_pause)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        transport_row.addWidget(self.pause_btn)
        transport_row.addWidget(self.stop_btn)
        side.addLayout(transport_row)

        actions_row = QHBoxLayout()
        self.roi_btn = QPushButton("Toggle ROI")
        self.roi_btn.clicked.connect(self._on_toggle_roi)
        self.reset_btn = QPushButton("Reset Reps")
        self.reset_btn.clicked.connect(self._on_reset_reps)
        actions_row.addWidget(self.roi_btn)
        actions_row.addWidget(self.reset_btn)
        side.addLayout(actions_row)

        btn_style = """
            QPushButton {
                background-color: rgba(255, 255, 255, 0.10);
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 8px;
                padding: 7px 9px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(255, 255, 255, 0.18); }
        """
        for btn in (
            self.refresh_cam_btn,
            self.open_video_btn,
            self.reset_roi_btn,
            self.pause_btn,
            self.stop_btn,
            self.roi_btn,
            self.reset_btn,
        ):
            btn.setStyleSheet(btn_style)

        root_layout.addWidget(inspector, stretch=0)

        self.refresh_cameras()
        if auto_start:
            self.start_pipeline()

    def _make_roi_spinbox(self, initial: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.05)
        spin.setDecimals(2)
        spin.setValue(initial)
        spin.valueChanged.connect(self._on_roi_changed)
        return spin

    def _load_config(self) -> PipelineConfig:
        raw_source = self.settings.value("source", 0)
        source: int | str
        if isinstance(raw_source, int):
            source = raw_source
        elif isinstance(raw_source, str) and raw_source.isdigit():
            source = int(raw_source)
        elif isinstance(raw_source, str) and Path(raw_source).is_file():
            source = raw_source
        else:
            source = 0

        model = str(self.settings.value("model", "lite"))
        if model not in MODEL_PRESETS:
            model = "lite"

        exercise = str(self.settings.value("exercise", "squat"))
        if exercise not in SUPPORTED_EXERCISES:
            exercise = "squat"

        raw_width = self.settings.value("target_width", 480)
        try:
            width = int(str(raw_width))
            if width <= 0:
                width = 480
        except ValueError:
            width = 480

        raw_draw_roi = self.settings.value("draw_roi", True)
        draw_roi = raw_draw_roi in (True, "true", "True", 1, "1")

        try:
            roi = ROI(
                x1=float(str(self.settings.value("roi_x1", DEFAULT_ROI.x1))),
                y1=float(str(self.settings.value("roi_y1", DEFAULT_ROI.y1))),
                x2=float(str(self.settings.value("roi_x2", DEFAULT_ROI.x2))),
                y2=float(str(self.settings.value("roi_y2", DEFAULT_ROI.y2))),
            )
        except ValueError:
            roi = DEFAULT_ROI

        return PipelineConfig(
            source=source,
            model=model,
            target_width=width,
            exercise=exercise,
            roi=roi,
            draw_roi=draw_roi,
        )

    def _save_config(self) -> None:
        self.settings.setValue("source", self.config.source)
        self.settings.setValue("model", self.config.model)
        self.settings.setValue("exercise", self.config.exercise)
        self.settings.setValue("target_width", self.config.target_width)
        self.settings.setValue("draw_roi", self.config.draw_roi)
        self.settings.setValue("roi_x1", self.config.roi.x1)
        self.settings.setValue("roi_y1", self.config.roi.y1)
        self.settings.setValue("roi_x2", self.config.roi.x2)
        self.settings.setValue("roi_y2", self.config.roi.y2)

    @staticmethod
    def _format_source_label(source: int | str) -> str:
        if isinstance(source, int):
            return f"Active: Camera {source}"
        return f"Active: {Path(source).name}"

    def refresh_cameras(self) -> None:
        """Discover available cameras and populate the camera selector."""
        cameras = discover_cameras()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()

        if not cameras:
            self.camera_combo.addItem("No cameras detected", None)
            self.camera_combo.setEnabled(False)
        else:
            self.camera_combo.setEnabled(True)
            selected_idx = 0
            for i, cam in enumerate(cameras):
                self.camera_combo.addItem(cam.name, cam.index)
                if isinstance(self.config.source, int) and cam.index == self.config.source:
                    selected_idx = i
            self.camera_combo.setCurrentIndex(selected_idx)

        self.camera_combo.blockSignals(False)

    def start_pipeline(self) -> None:
        self.stop_pipeline()
        self.worker = PipelineWorker(self.config)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.status_error.connect(self._on_error)
        self.worker.state_changed.connect(self._on_worker_state_changed)
        self.pause_btn.setText("Pause")
        self.worker.start()

    def stop_pipeline(self) -> None:
        if self.worker is not None:
            worker = self.worker
            self.worker = None
            worker.stop()
            try:
                worker.frame_ready.disconnect(self._on_frame_ready)
                worker.status_error.disconnect(self._on_error)
                worker.state_changed.disconnect(self._on_worker_state_changed)
            except (RuntimeError, TypeError):
                pass
            if worker.isRunning():
                if not worker.wait(3000):
                    logger.warning("PipelineWorker did not stop within timeout; waiting for clean exit")
                    worker.wait()
            worker.deleteLater()

    def _on_camera_changed(self, combo_idx: int) -> None:
        cam_idx = self.camera_combo.itemData(combo_idx)
        if cam_idx is None:
            return
        self.config = self.config.with_updates(source=int(cam_idx))
        self.source_label.setText(self._format_source_label(self.config.source))
        self._save_config()
        if self.worker is not None:
            self.start_pipeline()

    def _on_open_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if not file_path:
            return
        if not Path(file_path).is_file():
            self._on_error(f"Selected file does not exist: {file_path}")
            return
        self.config = self.config.with_updates(source=file_path)
        self.source_label.setText(self._format_source_label(file_path))
        self._save_config()
        self.start_pipeline()

    def _on_model_changed(self, value: str) -> None:
        self.config = self.config.with_updates(model=value)
        self._save_config()
        if self.worker is not None:
            self.start_pipeline()

    def _on_exercise_changed(self, value: str) -> None:
        self.config = self.config.with_updates(exercise=value)
        self._save_config()
        if self.worker is not None:
            self.worker.request_exercise(value)

    def _on_width_changed(self, value: str) -> None:
        width = int(value)
        self.config = self.config.with_updates(target_width=width)
        self._save_config()
        if self.worker is not None:
            self.worker.request_width(width)

    def _on_roi_changed(self) -> None:
        x1 = self.roi_x1_spin.value()
        y1 = self.roi_y1_spin.value()
        x2 = self.roi_x2_spin.value()
        y2 = self.roi_y2_spin.value()
        if x2 - x1 < 0.05 or y2 - y1 < 0.05:
            return
        new_roi = ROI(x1=x1, y1=y1, x2=x2, y2=y2)
        self.config = self.config.with_updates(roi=new_roi)
        self._save_config()
        if self.worker is not None:
            self.worker.request_roi(new_roi)

    def _on_reset_roi(self) -> None:
        for spin, val in (
            (self.roi_x1_spin, DEFAULT_ROI.x1),
            (self.roi_y1_spin, DEFAULT_ROI.y1),
            (self.roi_x2_spin, DEFAULT_ROI.x2),
            (self.roi_y2_spin, DEFAULT_ROI.y2),
        ):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
        self.config = self.config.with_updates(roi=DEFAULT_ROI)
        self._save_config()
        if self.worker is not None:
            self.worker.request_roi(DEFAULT_ROI)

    def _on_toggle_pause(self) -> None:
        if self.worker is None:
            self.start_pipeline()
            return
        if self.worker.is_paused:
            self.worker.resume()
            self.pause_btn.setText("Pause")
        else:
            self.worker.pause()
            self.pause_btn.setText("Resume")

    def _on_stop_clicked(self) -> None:
        self.stop_pipeline()
        self.pause_btn.setText("Start")
        self.status_pill.setText("STOPPED")
        self.video_label.setText("Pipeline stopped. Press Start to resume.")

    def _on_toggle_roi(self) -> None:
        new_draw = not self.config.draw_roi
        self.config = self.config.with_updates(draw_roi=new_draw)
        self._save_config()
        if self.worker is not None:
            self.worker.request_draw_roi(new_draw)

    def _on_reset_reps(self) -> None:
        if self.worker is not None:
            self.worker.request_reset_reps()
        self.rep_value.setText("0")

    def _on_worker_state_changed(self, state: str) -> None:
        if state == "PAUSED":
            self.status_pill.setText("PAUSED")

    def _on_error(self, message: str) -> None:
        self.status_pill.setText("STREAM ERROR")
        self.status_pill.setStyleSheet(
            "padding: 6px 12px; border-radius: 999px; color: #FF453A; background: rgba(255,69,58,0.16); font-weight: 600;"
        )
        self.angles_label.setText(message)

    def _on_frame_ready(
        self,
        bgr: np.ndarray,
        status: str,
        fps: float,
        reps: int,
        stage: str,
        angles: dict[str, float] | None,
    ) -> None:
        sender_worker = self.sender()
        try:
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qimg).scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.video_label.setPixmap(pixmap)

            self.status_pill.setText(status)
            if status == "POSE DETECTED":
                self.status_pill.setStyleSheet(
                    "padding: 6px 12px; border-radius: 999px; color: #30D158; background: rgba(48,209,88,0.16); font-weight: 600;"
                )
            elif status.startswith("FACE ONLY"):
                self.status_pill.setStyleSheet(
                    "padding: 6px 12px; border-radius: 999px; color: #64D2FF; background: rgba(100,210,255,0.16); font-weight: 600;"
                )
            else:
                self.status_pill.setStyleSheet(
                    "padding: 6px 12px; border-radius: 999px; color: #FF9F0A; background: rgba(255,159,10,0.16); font-weight: 600;"
                )

            self.rep_value.setText(str(reps))
            self.rep_label.setText(f"COMPLETED REPS · {stage}")
            self.fps_label.setText(f"FPS: {fps:.1f}")

            if angles:
                formatted = [f"{k.replace('_', ' ').title()}: {v:.0f}°" for k, v in angles.items()]
                self.angles_label.setText("\n".join(formatted))
            else:
                self.angles_label.setText("Joints: Not visible in ROI")
        finally:
            if isinstance(sender_worker, PipelineWorker):
                sender_worker.mark_ui_done()
            elif self.worker is not None:
                self.worker.mark_ui_done()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        elif key == Qt.Key.Key_R:
            self._on_reset_reps()
        elif key == Qt.Key.Key_G:
            self._on_toggle_roi()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_config()
        self.stop_pipeline()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = PoseStudioWindow()
    win.show()
    return app.exec()
