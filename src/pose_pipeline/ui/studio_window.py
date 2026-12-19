"""PySide6 Pose Studio desktop window: layout composition, settings, and signal wiring."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from pose_pipeline.audio import SOUND_THEMES, AudioAssistant
from pose_pipeline.capture import discover_cameras
from pose_pipeline.config import (
    DEFAULT_ROI,
    MODEL_PRESETS,
    SUPPORTED_EXERCISES,
    SUPPORTED_WIDTHS,
    PipelineConfig,
)
from pose_pipeline.preprocess import ROI
from pose_pipeline.ui.styles import (
    ANGLES_LABEL_STYLE,
    REP_CAPTION_STYLE,
    STATUS_PILL_DEFAULT_STYLE,
    STATUS_PILL_ERROR_STYLE,
    SUBTLE_LABEL_STYLE,
    VIDEO_CANVAS_STYLE,
    WINDOW_STYLE,
    status_pill_style,
    ui_font as _ui_font,
)
from pose_pipeline.ui.widgets import GlassCard, make_action_button, make_roi_spinbox
from pose_pipeline.ui.worker import PipelineWorker

logger = logging.getLogger(__name__)

__all__ = ["GlassCard", "PipelineWorker", "PoseStudioWindow", "_ui_font", "main"]


class PoseStudioWindow(QMainWindow):
    """Main desktop window with persistent settings, source selection, ROI editor, and telemetry."""

    def __init__(
        self,
        *,
        settings: QSettings | None = None,
        auto_start: bool = True,
        audio: AudioAssistant | None = None,
        muted: bool | None = None,
        voice_enabled: bool | None = None,
        sfx_enabled: bool = True,
        volume: float | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings or QSettings("PoseStudio", "PosePipeline")
        self.config = self._load_config()
        self.worker: PipelineWorker | None = None
        self._current_reps = 0

        self._owns_audio = audio is None
        self.audio = self._init_audio(
            audio=audio,
            muted=muted,
            voice_enabled=voice_enabled,
            sfx_enabled=sfx_enabled,
            volume=volume,
        )

        self._build_ui()
        self.refresh_cameras()
        if auto_start:
            self.start_pipeline()

    def _init_audio(
        self,
        *,
        audio: AudioAssistant | None,
        muted: bool | None,
        voice_enabled: bool | None,
        sfx_enabled: bool,
        volume: float | None,
    ) -> AudioAssistant:
        saved_muted = self.settings.value("muted", False) in (True, "true", "True", 1, "1")
        saved_voice = self.settings.value("voice_enabled", True) in (True, "true", "True", 1, "1")
        saved_theme = str(self.settings.value("sound_theme", "Minimal"))
        if saved_theme not in SOUND_THEMES:
            saved_theme = "Minimal"
        try:
            saved_volume = max(0.0, min(1.0, float(str(self.settings.value("volume", 0.8)))))
        except ValueError:
            saved_volume = 0.8

        initial_muted = saved_muted if muted is None else muted
        initial_voice = saved_voice if voice_enabled is None else voice_enabled
        initial_volume = saved_volume if volume is None else max(0.0, min(1.0, volume))

        instance = audio if audio is not None else AudioAssistant(
            muted=initial_muted,
            voice_enabled=initial_voice,
            sfx_enabled=sfx_enabled,
            volume=initial_volume,
            theme=saved_theme,
        )
        if muted is not None:
            instance.set_muted(muted)
        if voice_enabled is not None:
            instance.set_voice_enabled(voice_enabled)
        if volume is not None:
            instance.set_volume(initial_volume)
        return instance

    def _build_ui(self) -> None:
        self.setWindowTitle("Pose Studio")
        self.setMinimumSize(820, 620)
        self.resize(1200, 760)
        self.setFont(_ui_font(10))
        self.setStyleSheet(WINDOW_STYLE)

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        self.video_label = QLabel("Initializing video pipeline...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(1, 1)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video_label.setStyleSheet(VIDEO_CANVAS_STYLE)
        root_layout.addWidget(self.video_label, stretch=3)

        inspector = GlassCard()
        inspector.setFixedWidth(316)
        side = QVBoxLayout(inspector)
        side.setContentsMargins(18, 18, 18, 18)
        side.setSpacing(8)

        self._build_telemetry_section(side)
        side.addStretch(1)
        self._build_source_section(side)
        self._build_model_and_exercise_section(side)
        self._build_roi_section(side)
        self._build_controls_section(side)
        self._build_audio_section(side)

        root_layout.addWidget(inspector, stretch=0)

    def _build_telemetry_section(self, side: QVBoxLayout) -> None:
        title = QLabel("Telemetry")
        title.setFont(_ui_font(16, QFont.Weight.DemiBold))
        side.addWidget(title)

        self.status_pill = QLabel("WAITING")
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_pill.setStyleSheet(STATUS_PILL_DEFAULT_STYLE)
        side.addWidget(self.status_pill)

        self.rep_value = QLabel("0")
        self.rep_value.setFont(_ui_font(38, QFont.Weight.Bold))
        self.rep_label = QLabel("COMPLETED REPS")
        self.rep_label.setStyleSheet(REP_CAPTION_STYLE)
        side.addWidget(self.rep_value)
        side.addWidget(self.rep_label)

        self.fps_label = QLabel("FPS: --")
        self.angles_label = QLabel("Joints: Waiting for ROI")
        self.angles_label.setWordWrap(True)
        self.angles_label.setStyleSheet(ANGLES_LABEL_STYLE)
        side.addWidget(self.fps_label)
        side.addWidget(self.angles_label)

    def _build_source_section(self, side: QVBoxLayout) -> None:
        side.addWidget(QLabel("Input Source"))
        source_row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        source_row.addWidget(self.camera_combo, stretch=1)

        self.refresh_cam_btn = make_action_button("Refresh", self.refresh_cameras)
        source_row.addWidget(self.refresh_cam_btn)
        side.addLayout(source_row)

        source_btns = QHBoxLayout()
        self.use_camera_btn = make_action_button("Use Camera", self._on_use_camera)
        self.open_video_btn = make_action_button("Open Video", self._on_open_video)
        source_btns.addWidget(self.use_camera_btn)
        source_btns.addWidget(self.open_video_btn)
        side.addLayout(source_btns)

        self.loop_video_chk = QCheckBox("Loop Video")
        self.loop_video_chk.setChecked(self.config.loop_video)
        self.loop_video_chk.toggled.connect(self._on_loop_video_toggled)
        side.addWidget(self.loop_video_chk)

        self.source_label = QLabel(self._format_source_label(self.config.source))
        self.source_label.setStyleSheet(SUBTLE_LABEL_STYLE)
        self.source_label.setWordWrap(True)
        side.addWidget(self.source_label)

    def _build_model_and_exercise_section(self, side: QVBoxLayout) -> None:
        side.addWidget(QLabel("Pose Model"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(MODEL_PRESETS.keys()))
        self.model_combo.setCurrentText(
            self.config.model if self.config.model in MODEL_PRESETS else "lite"
        )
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

    def _build_roi_section(self, side: QVBoxLayout) -> None:
        roi_header = QHBoxLayout()
        roi_header.addWidget(QLabel("ROI Bounds (0.0 - 1.0)"))
        self.reset_roi_btn = make_action_button("Reset ROI", self._on_reset_roi)
        roi_header.addWidget(self.reset_roi_btn)
        side.addLayout(roi_header)

        roi_grid = QGridLayout()
        self.roi_x1_spin = make_roi_spinbox(self.config.roi.x1, self._on_roi_changed)
        self.roi_y1_spin = make_roi_spinbox(self.config.roi.y1, self._on_roi_changed)
        self.roi_x2_spin = make_roi_spinbox(self.config.roi.x2, self._on_roi_changed)
        self.roi_y2_spin = make_roi_spinbox(self.config.roi.y2, self._on_roi_changed)
        roi_grid.addWidget(QLabel("L"), 0, 0)
        roi_grid.addWidget(self.roi_x1_spin, 0, 1)
        roi_grid.addWidget(QLabel("T"), 0, 2)
        roi_grid.addWidget(self.roi_y1_spin, 0, 3)
        roi_grid.addWidget(QLabel("R"), 1, 0)
        roi_grid.addWidget(self.roi_x2_spin, 1, 1)
        roi_grid.addWidget(QLabel("B"), 1, 2)
        roi_grid.addWidget(self.roi_y2_spin, 1, 3)
        side.addLayout(roi_grid)

    def _build_controls_section(self, side: QVBoxLayout) -> None:
        transport_row = QHBoxLayout()
        self.pause_btn = make_action_button("Pause", self._on_toggle_pause)
        self.stop_btn = make_action_button("Stop", self._on_stop_clicked)
        transport_row.addWidget(self.pause_btn)
        transport_row.addWidget(self.stop_btn)
        side.addLayout(transport_row)

        actions_row = QHBoxLayout()
        self.roi_btn = make_action_button("Toggle ROI", self._on_toggle_roi)
        self.reset_btn = make_action_button("Reset Reps", self._on_reset_reps)
        actions_row.addWidget(self.roi_btn)
        actions_row.addWidget(self.reset_btn)
        side.addLayout(actions_row)

    def _build_audio_section(self, side: QVBoxLayout) -> None:
        audio_row = QHBoxLayout()
        self.mute_btn = make_action_button(
            "Unmute" if self.audio.muted else "Mute", self._on_toggle_mute
        )
        self.voice_btn = make_action_button(
            "Voice + SFX" if self.audio.voice_enabled else "SFX Only", self._on_toggle_voice
        )
        audio_row.addWidget(self.mute_btn)
        audio_row.addWidget(self.voice_btn)
        side.addLayout(audio_row)

        theme_vol_row = QHBoxLayout()
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(list(SOUND_THEMES))
        self.theme_combo.setCurrentText(self.audio.theme)
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)
        theme_vol_row.addWidget(self.theme_combo)

        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(round(self.audio.volume * 100))
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        theme_vol_row.addWidget(self.volume_slider, stretch=1)

        self.volume_label = QLabel(f"{self.volume_slider.value()}%")
        self.volume_label.setFixedWidth(36)
        theme_vol_row.addWidget(self.volume_label)
        side.addLayout(theme_vol_row)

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

        draw_roi = self.settings.value("draw_roi", True) in (True, "true", "True", 1, "1")
        loop_video = self.settings.value("loop_video", False) in (True, "true", "True", 1, "1")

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
            loop_video=loop_video,
        )

    def _save_config(self) -> None:
        self.settings.setValue("source", self.config.source)
        self.settings.setValue("model", self.config.model)
        self.settings.setValue("exercise", self.config.exercise)
        self.settings.setValue("target_width", self.config.target_width)
        self.settings.setValue("draw_roi", self.config.draw_roi)
        self.settings.setValue("loop_video", self.config.loop_video)
        self.settings.setValue("roi_x1", self.config.roi.x1)
        self.settings.setValue("roi_y1", self.config.roi.y1)
        self.settings.setValue("roi_x2", self.config.roi.x2)
        self.settings.setValue("roi_y2", self.config.roi.y2)
        self.settings.setValue("muted", self.audio.muted)
        self.settings.setValue("voice_enabled", self.audio.voice_enabled)
        self.settings.setValue("volume", self.audio.volume)
        self.settings.setValue("sound_theme", self.audio.theme)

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
        self.worker = PipelineWorker(self.config, audio=self.audio)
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

    def switch_source(self, new_source: int | str, *, start: bool = True) -> None:
        """Cleanly switch between a live camera index and a local video file path."""
        self.stop_pipeline()
        self._current_reps = 0
        self.rep_value.setText("0")
        self.config = self.config.with_updates(source=new_source)
        self.source_label.setText(self._format_source_label(new_source))
        self._save_config()
        self.audio.notify_source_changed(new_source)
        if start:
            self.start_pipeline()

    def _on_camera_changed(self, combo_idx: int) -> None:
        cam_idx = self.camera_combo.itemData(combo_idx)
        if cam_idx is None:
            return
        self.switch_source(int(cam_idx), start=self.worker is not None)

    def _on_use_camera(self) -> None:
        cam_data = self.camera_combo.currentData()
        cam_idx = int(cam_data) if cam_data is not None else 0
        self.switch_source(cam_idx)

    def _on_loop_video_toggled(self, checked: bool) -> None:
        self.config = self.config.with_updates(loop_video=checked)
        self._save_config()
        if self.worker is not None and isinstance(self.config.source, str):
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
        self.switch_source(file_path)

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
        self.audio.notify_exercise_changed(value)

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
        reps = self._current_reps
        self.stop_pipeline()
        if reps > 0:
            self.audio.notify_session_summary(reps, self.config.exercise)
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
        prev_reps = self._current_reps
        self._current_reps = 0
        if self.worker is not None:
            self.worker.request_reset_reps()
        self.rep_value.setText("0")
        self.audio.notify_reps_reset(previous_reps=prev_reps, exercise=self.config.exercise)

    def _on_toggle_mute(self) -> None:
        is_muted = self.audio.toggle_mute()
        self.mute_btn.setText("Unmute" if is_muted else "Mute")
        self._save_config()

    def _on_toggle_voice(self) -> None:
        voice_on = self.audio.toggle_voice()
        self.voice_btn.setText("Voice + SFX" if voice_on else "SFX Only")
        self._save_config()

    def _on_theme_changed(self, theme: str) -> None:
        self.audio.set_theme(theme)
        self._save_config()

    def _on_volume_changed(self, value: int) -> None:
        self.volume_label.setText(f"{value}%")
        self.audio.set_volume(value / 100.0)
        self._save_config()

    def _on_worker_state_changed(self, state: str) -> None:
        if state == "PAUSED":
            self.status_pill.setText("PAUSED")

    def _on_error(self, message: str) -> None:
        self.status_pill.setText("STREAM ERROR")
        self.status_pill.setStyleSheet(STATUS_PILL_ERROR_STYLE)
        self.angles_label.setText(message)
        self.audio.notify_error(message)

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
                Qt.TransformationMode.FastTransformation,
            )
            self.video_label.setPixmap(pixmap)

            self.status_pill.setText(status)
            self.status_pill.setStyleSheet(status_pill_style(status))

            self._current_reps = reps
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
        elif key == Qt.Key.Key_M:
            self._on_toggle_mute()
        elif key == Qt.Key.Key_V:
            self._on_toggle_voice()
        elif key == Qt.Key.Key_C:
            self._on_use_camera()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_config()
        self.stop_pipeline()
        if self._owns_audio:
            self.audio.close()
        super().closeEvent(event)


def main(
    *,
    muted: bool | None = None,
    voice_enabled: bool | None = None,
    sfx_enabled: bool = True,
    volume: float | None = None,
) -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = PoseStudioWindow(
        muted=muted,
        voice_enabled=voice_enabled,
        sfx_enabled=sfx_enabled,
        volume=volume,
    )
    win.show()
    return app.exec()
