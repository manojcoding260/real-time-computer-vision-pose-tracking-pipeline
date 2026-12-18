"""Apple-inspired PySide6 desktop shell for the Pose Tracking Pipeline."""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pose_pipeline.capture import VideoCaptureStream
from pose_pipeline.pose_detector import PoseDetector, RepCounterState
from pose_pipeline.preprocess import ROI, preprocess_frame
from pose_pipeline.visualizer import FPSTracker, draw_pose_landmarks, draw_roi_box


class PipelineWorker(QThread):
    """Runs capture, MediaPipe inference, and ROI compositing off the UI thread."""

    frame_ready = Signal(np.ndarray, str, float, int, str, object)
    status_error = Signal(str)

    def __init__(
        self,
        source: int | str = 0,
        model_path: str = "pose_landmarker_lite.task",
        target_width: int = 480,
        exercise: str = "squat",
        draw_roi: bool = True,
    ) -> None:
        super().__init__()
        self.source = source
        self.model_path = model_path
        self.target_width = target_width
        self.exercise = exercise
        self.draw_roi = draw_roi
        self._running = True
        self._reset_requested = False
        self.roi = ROI(0.15, 0.05, 0.85, 0.95)
        self.rep_counter = RepCounterState(exercise=exercise)

    def request_reset_reps(self) -> None:
        self._reset_requested = True

    def set_exercise(self, exercise: str) -> None:
        self.exercise = exercise
        self.rep_counter = RepCounterState(exercise=exercise)

    def set_width(self, width: int) -> None:
        self.target_width = width

    def stop(self) -> None:
        self._running = False

    def _select_angle(self, angles: dict[str, float] | None) -> float | None:
        if not angles:
            return None
        keys = ("left_knee", "right_knee") if self.exercise == "squat" else ("left_elbow", "right_elbow")
        vals = [angles[k] for k in keys if k in angles]
        return sum(vals) / len(vals) if vals else None

    def run(self) -> None:
        fps_tracker = FPSTracker(smoothing=0.15)
        start_time = time.perf_counter()
        last_ts = -1

        try:
            with (
                VideoCaptureStream(source=self.source, reconnect=True) as stream,
                PoseDetector(model_path=self.model_path, compute_angles=True) as detector,
            ):
                for frame in stream.frames():
                    if not self._running:
                        break

                    if self._reset_requested:
                        self.rep_counter.reps = 0
                        self.rep_counter.stage = "UP"
                        self._reset_requested = False

                    prep = preprocess_frame(frame, target_width=self.target_width, roi=self.roi)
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

                    if self.draw_roi:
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
    """Main desktop window with floating telemetry and inspector controls."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Pose Studio")
        self.setMinimumSize(760, 520)
        self.resize(1120, 700)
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
        inspector.setFixedWidth(280)
        side = QVBoxLayout(inspector)
        side.setContentsMargins(18, 18, 18, 18)
        side.setSpacing(14)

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
        self.rep_value.setFont(QFont("SF Pro Display", 44, QFont.Weight.Bold))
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

        side.addWidget(QLabel("Exercise"))
        self.exercise_combo = QComboBox()
        self.exercise_combo.addItems(["squat", "curl"])
        self.exercise_combo.currentTextChanged.connect(self._on_exercise_changed)
        side.addWidget(self.exercise_combo)

        side.addWidget(QLabel("Processing Width"))
        self.width_combo = QComboBox()
        self.width_combo.addItems(["384", "480", "640"])
        self.width_combo.setCurrentText("480")
        self.width_combo.currentTextChanged.connect(self._on_width_changed)
        side.addWidget(self.width_combo)

        self.roi_btn = QPushButton("Toggle ROI Box")
        self.roi_btn.clicked.connect(self._on_toggle_roi)
        self.reset_btn = QPushButton("Reset Reps")
        self.reset_btn.clicked.connect(self._on_reset_reps)
        for btn in (self.roi_btn, self.reset_btn):
            btn.setStyleSheet(
                """
                QPushButton {
                    background-color: rgba(255, 255, 255, 0.10);
                    border: 1px solid rgba(255, 255, 255, 0.14);
                    border-radius: 10px;
                    padding: 10px;
                    font-weight: 600;
                }
                QPushButton:hover { background-color: rgba(255, 255, 255, 0.18); }
                """
            )
        side.addWidget(self.roi_btn)
        side.addWidget(self.reset_btn)

        root_layout.addWidget(inspector, stretch=0)

        self.worker = PipelineWorker()
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.status_error.connect(self._on_error)
        self.worker.start()

    def _on_exercise_changed(self, value: str) -> None:
        self.worker.set_exercise(value)

    def _on_width_changed(self, value: str) -> None:
        self.worker.set_width(int(value))

    def _on_toggle_roi(self) -> None:
        self.worker.draw_roi = not self.worker.draw_roi

    def _on_reset_reps(self) -> None:
        self.worker.request_reset_reps()

    def _on_error(self, message: str) -> None:
        self.status_pill.setText("STREAM ERROR")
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
        self.worker.stop()
        self.worker.wait(2000)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = PoseStudioWindow()
    win.show()
    return app.exec()
