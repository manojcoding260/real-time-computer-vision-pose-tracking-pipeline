"""Apple-inspired PySide6 desktop shell for the Pose Tracking Pipeline."""

from __future__ import annotations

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
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pose_pipeline.capture import VideoCaptureStream
from pose_pipeline.config import (
    MODEL_PRESETS,
    SUPPORTED_EXERCISES,
    SUPPORTED_WIDTHS,
    PipelineConfig,
)
from pose_pipeline.pose_detector import PoseDetector, RepCounterState
from pose_pipeline.preprocess import preprocess_frame
from pose_pipeline.visualizer import FPSTracker, draw_pose_landmarks, draw_roi_box


class PipelineWorker(QThread):
    """Runs capture, MediaPipe inference, and ROI compositing off the UI thread."""

    frame_ready = Signal(np.ndarray, str, float, int, str, object)
    status_error = Signal(str)
    state_changed = Signal(str)

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__()
        self.config = config
        self._running = True
        self._pause_event = threading.Event()
        self._pause_event.set()  # Unpaused by default
        self._reset_requested = False
        self.rep_counter = RepCounterState(exercise=config.exercise)

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def pause(self) -> None:
        self._pause_event.clear()
        self.state_changed.emit("PAUSED")

    def resume(self) -> None:
        self._pause_event.set()
        self.state_changed.emit("RUNNING")

    def request_reset_reps(self) -> None:
        self._reset_requested = True

    def set_exercise(self, exercise: str) -> None:
        self.config.exercise = exercise
        self.rep_counter = RepCounterState(exercise=exercise)

    def set_width(self, width: int) -> None:
        self.config.target_width = width

    def stop(self) -> None:
        self._running = False
        self._pause_event.set()  # Unblock if paused so thread can exit

    def _select_angle(self, angles: dict[str, float] | None) -> float | None:
        if not angles:
            return None
        keys = (
            ("left_knee", "right_knee")
            if self.config.exercise == "squat"
            else ("left_elbow", "right_elbow")
        )
        vals = [angles[k] for k in keys if k in angles]
        return sum(vals) / len(vals) if vals else None

    def run(self) -> None:
        fps_tracker = FPSTracker(smoothing=0.15)
        start_time = time.perf_counter()
        last_ts = -1

        try:
            model_path = str(self.config.resolved_model_path())
            self.state_changed.emit("RUNNING")
            with (
                VideoCaptureStream(
                    source=self.config.source,
                    reconnect=self.config.reconnect,
                ) as stream,
                PoseDetector(
                    model_path=model_path,
                    min_detection_confidence=self.config.min_detection_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                    compute_angles=True,
                ) as detector,
            ):
                for frame in stream.frames():
                    if not self._running:
                        break

                    # Block cleanly while paused without dropping the stream
                    while self.is_paused and self._running:
                        self._pause_event.wait(timeout=0.1)
                    if not self._running:
                        break

                    if self._reset_requested:
                        self.rep_counter.reps = 0
                        self.rep_counter.stage = "UP"
                        self._reset_requested = False

                    prep = preprocess_frame(
                        frame,
                        target_width=self.config.target_width,
                        roi=self.config.roi,
                    )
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
                        output[oy : oy + rh, ox : ox + rw] = annotated

                    if self.config.draw_roi:
                        draw_roi_box(output, (ox, oy), (rw, rh), color=(255, 214, 10), thickness=1)

                    angle = self._select_angle(det.angles_deg if det.body_visible else None)
                    self.rep_counter.update(angle)

                    self.frame_ready.emit(
                        output,
                        det.status_label,
                        fps,
                        self.rep_counter.reps,
                        self.rep_counter.stage,
                        det.angles_deg if det.body_visible else None,
                    )
        except Exception as exc:  # noqa: BLE001
            self.status_error.emit(str(exc))
        finally:
            self.state_changed.emit("STOPPED")


class GlassCard(QFrame):
    """Translucent Apple-style card container."""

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
    """Main desktop window with persistent settings, source selection, and telemetry."""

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
        self.setMinimumSize(780, 560)
        self.resize(1160, 720)
        self.setStyleSheet("background-color: #0B0D10; color: #F5F7FA;")

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        # Video canvas
        self.video_label = QLabel("Initializing camera...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet(
            "background-color: #11141A; border-radius: 18px; border: 1px solid rgba(255,255,255,0.08);"
        )
        root_layout.addWidget(self.video_label, stretch=3)

        # Right inspector panel
        inspector = GlassCard()
        inspector.setFixedWidth(296)
        side = QVBoxLayout(inspector)
        side.setContentsMargins(18, 18, 18, 18)
        side.setSpacing(10)

        title = QLabel("Telemetry")
        title.setFont(QFont("SF Pro Display", 18, QFont.Weight.DemiBold))
        side.addWidget(title)

        self.status_pill = QLabel("WAITING")
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_pill.setStyleSheet(
            "padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,0.08); font-weight: 600;"
        )
        side.addWidget(self.status_pill)

        self.rep_value = QLabel("0")
        self.rep_value.setFont(QFont("SF Pro Display", 42, QFont.Weight.Bold))
        self.rep_label = QLabel("COMPLETED REPS")
        self.rep_label.setStyleSheet("color: #8E95A2; font-size: 11px; letter-spacing: 1px;")
        side.addWidget(self.rep_value)
        side.addWidget(self.rep_label)

        self.fps_label = QLabel("FPS: --")
        self.angles_label = QLabel("Joints: Waiting for ROI")
        self.angles_label.setWordWrap(True)
        self.angles_label.setStyleSheet("color: #C7D0DC; font-size: 13px;")
        side.addWidget(self.fps_label)
        side.addWidget(self.angles_label)

        side.addStretch(1)

        # Input Source Controls
        side.addWidget(QLabel("Input Source"))
        source_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["Camera 0", "Camera 1", "Camera 2"])
        if isinstance(self.config.source, int) and 0 <= self.config.source <= 2:
            self.camera_combo.setCurrentIndex(self.config.source)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        source_row.addWidget(self.camera_combo, stretch=1)

        self.open_video_btn = QPushButton("Video...")
        self.open_video_btn.clicked.connect(self._on_open_video)
        source_row.addWidget(self.open_video_btn)
        side.addLayout(source_row)

        self.source_label = QLabel(self._format_source_label(self.config.source))
        self.source_label.setStyleSheet("color: #8E95A2; font-size: 11px;")
        self.source_label.setWordWrap(True)
        side.addWidget(self.source_label)

        # Model Selector
        side.addWidget(QLabel("Pose Model"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(MODEL_PRESETS.keys()))
        self.model_combo.setCurrentText(self.config.model if self.config.model in MODEL_PRESETS else "lite")
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        side.addWidget(self.model_combo)

        # Exercise Selector
        side.addWidget(QLabel("Exercise"))
        self.exercise_combo = QComboBox()
        self.exercise_combo.addItems(list(SUPPORTED_EXERCISES))
        self.exercise_combo.setCurrentText(self.config.exercise)
        self.exercise_combo.currentTextChanged.connect(self._on_exercise_changed)
        side.addWidget(self.exercise_combo)

        # Processing Width Selector
        side.addWidget(QLabel("Processing Width"))
        self.width_combo = QComboBox()
        self.width_combo.addItems([str(w) for w in SUPPORTED_WIDTHS])
        self.width_combo.setCurrentText(str(self.config.target_width))
        self.width_combo.currentTextChanged.connect(self._on_width_changed)
        side.addWidget(self.width_combo)

        # Transport Controls
        transport_row = QHBoxLayout()
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self._on_toggle_pause)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        transport_row.addWidget(self.pause_btn)
        transport_row.addWidget(self.stop_btn)
        side.addLayout(transport_row)

        self.roi_btn = QPushButton("Toggle ROI Box")
        self.roi_btn.clicked.connect(self._on_toggle_roi)
        self.reset_btn = QPushButton("Reset Reps")
        self.reset_btn.clicked.connect(self._on_reset_reps)

        btn_style = """
            QPushButton {
                background-color: rgba(255, 255, 255, 0.10);
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 10px;
                padding: 8px 10px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(255, 255, 255, 0.18); }
        """
        for btn in (self.open_video_btn, self.pause_btn, self.stop_btn, self.roi_btn, self.reset_btn):
            btn.setStyleSheet(btn_style)

        side.addWidget(self.roi_btn)
        side.addWidget(self.reset_btn)

        root_layout.addWidget(inspector, stretch=0)

        if auto_start:
            self.start_pipeline()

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

        return PipelineConfig(
            source=source,
            model=model,
            target_width=width,
            exercise=exercise,
            draw_roi=draw_roi,
        )

    def _save_config(self) -> None:
        self.settings.setValue("source", self.config.source)
        self.settings.setValue("model", self.config.model)
        self.settings.setValue("exercise", self.config.exercise)
        self.settings.setValue("target_width", self.config.target_width)
        self.settings.setValue("draw_roi", self.config.draw_roi)

    @staticmethod
    def _format_source_label(source: int | str) -> str:
        if isinstance(source, int):
            return f"Active: Camera {source}"
        return f"Active: {Path(source).name}"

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
            self.worker.stop()
            self.worker.wait(2500)
            self.worker.deleteLater()
            self.worker = None

    def _on_camera_changed(self, index: int) -> None:
        self.config.source = index
        self.source_label.setText(self._format_source_label(index))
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
        self.config.source = file_path
        self.source_label.setText(self._format_source_label(file_path))
        self._save_config()
        self.start_pipeline()

    def _on_model_changed(self, value: str) -> None:
        self.config.model = value
        self._save_config()
        if self.worker is not None:
            self.start_pipeline()

    def _on_exercise_changed(self, value: str) -> None:
        self.config.exercise = value
        self._save_config()
        if self.worker is not None:
            self.worker.set_exercise(value)

    def _on_width_changed(self, value: str) -> None:
        width = int(value)
        self.config.target_width = width
        self._save_config()
        if self.worker is not None:
            self.worker.set_width(width)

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
        self.config.draw_roi = not self.config.draw_roi
        self._save_config()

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
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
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
