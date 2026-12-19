"""UI and worker concurrency tests for PoseStudioWindow and PipelineWorker."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
import pytest

from pose_pipeline.config import DEFAULT_ROI, PipelineConfig
from pose_pipeline.pose_detector import RepCounterState
from pose_pipeline.preprocess import ROI
from pose_pipeline.ui.studio_window import PipelineWorker, PoseStudioWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def test_studio_window_persists_settings_and_roi_editor(tmp_path: Path) -> None:
    _get_app()
    ini_path = str(tmp_path / "settings.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)

    win = PoseStudioWindow(settings=settings, auto_start=False)
    win.exercise_combo.setCurrentText("curl")
    win.width_combo.setCurrentText("640")
    win._on_toggle_roi()

    # Adjust ROI bounds via spinboxes
    win.roi_x1_spin.setValue(0.20)
    win.roi_y1_spin.setValue(0.10)
    win.roi_x2_spin.setValue(0.80)
    win.roi_y2_spin.setValue(0.90)
    assert win.config.roi == ROI(0.20, 0.10, 0.80, 0.90)

    # Inverted ROI should be ignored rather than crashing
    win.roi_x1_spin.setValue(0.90)
    assert win.config.roi == ROI(0.20, 0.10, 0.80, 0.90)

    win._on_error("Simulated camera error")
    assert win.status_pill.text() == "STREAM ERROR"
    win.close()

    # Re-open with the same QSettings file and verify persistence
    settings2 = QSettings(ini_path, QSettings.Format.IniFormat)
    win2 = PoseStudioWindow(settings=settings2, auto_start=False)
    assert win2.config.exercise == "curl"
    assert win2.config.target_width == 640
    assert win2.config.draw_roi is False
    assert win2.config.roi == ROI(0.20, 0.10, 0.80, 0.90)

    # Reset ROI restores DEFAULT_ROI
    win2._on_reset_roi()
    assert win2.config.roi == DEFAULT_ROI
    win2.close()


def test_pipeline_worker_thread_safe_param_draining_and_pause() -> None:
    _get_app()
    cfg = PipelineConfig(source=0, model="lite", target_width=480, exercise="squat")
    worker = PipelineWorker(cfg)

    assert not worker.is_paused
    worker.pause()
    assert worker.is_paused
    worker.resume()
    assert not worker.is_paused

    rep = RepCounterState(exercise="squat", reps=3, stage="DOWN")
    worker.request_width(640)
    worker.request_roi(ROI(0.1, 0.1, 0.9, 0.9))
    worker.request_draw_roi(False)
    worker.request_exercise("curl")

    ex, w, roi, draw, new_rep = worker._drain_updates(
        "squat", 480, DEFAULT_ROI, True, rep
    )
    assert ex == "curl"
    assert w == 640
    assert roi == ROI(0.1, 0.1, 0.9, 0.9)
    assert draw is False
    assert new_rep.exercise == "curl"
    assert new_rep.reps == 0

    worker.request_reset_reps()
    new_rep.reps = 5
    _, _, _, _, reset_rep = worker._drain_updates(ex, w, roi, draw, new_rep)
    assert reset_rep.reps == 0

    # Backpressure flag & stop flag
    worker._ui_busy.set()
    worker.mark_ui_done()
    assert not worker._ui_busy.is_set()

    worker.stop()
    assert worker.is_stopped


def test_alternating_curl_angle_selection_and_thresholds() -> None:
    # Left elbow flexed (45 deg), right elbow extended (170 deg) -> picks 45.0
    angles = {"left_elbow": 45.0, "right_elbow": 170.0}
    selected = PipelineWorker._select_angle(angles, "curl")
    assert selected == pytest.approx(45.0)

    down_t, up_t = PipelineWorker._exercise_thresholds("curl")
    counter = RepCounterState(exercise="curl")
    counter.update(selected, down_threshold=down_t, up_threshold=up_t)
    counter.update(48.0, down_threshold=down_t, up_threshold=up_t)
    assert counter.stage == "DOWN"
    counter.update(165.0, down_threshold=down_t, up_threshold=up_t)
    counter.update(168.0, down_threshold=down_t, up_threshold=up_t)
    assert counter.reps == 1


def test_studio_window_shrinkable_label_and_backpressure_finally(tmp_path: Path) -> None:
    _get_app()
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    win = PoseStudioWindow(settings=settings, auto_start=False)
    assert win.video_label.minimumWidth() == 1
    assert win.video_label.minimumHeight() == 1

    # _on_frame_ready must clear _ui_busy even when passed an invalid frame (finally block)
    worker = PipelineWorker(win.config)
    win.worker = worker
    worker._ui_busy.set()
    try:
        win._on_frame_ready(None, "NO POSE", 30.0, 0, "UP", None)  # type: ignore[arg-type]
    except Exception:
        pass
    assert not worker._ui_busy.is_set()
    win.worker = None
    win.close()


def test_studio_window_video_to_camera_switch_and_audio_controls(tmp_path: Path) -> None:
    _get_app()
    ini_path = str(tmp_path / "switch.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)
    win = PoseStudioWindow(settings=settings, auto_start=False)

    # Switch to a video file, simulate stopped EOF state, then switch back to camera 0
    win.switch_source("workout.mp4", start=False)
    assert win.config.source == "workout.mp4"
    assert "workout.mp4" in win.source_label.text()

    win.switch_source(0, start=False)
    assert win.config.source == 0
    assert "Camera 0" in win.source_label.text()

    # Audio & loop controls persist
    win.loop_video_chk.setChecked(True)
    win._on_toggle_voice()
    win.theme_combo.setCurrentText("Gym")
    win.volume_slider.setValue(45)
    win.close()

    settings2 = QSettings(ini_path, QSettings.Format.IniFormat)
    win2 = PoseStudioWindow(settings=settings2, auto_start=False)
    assert win2.config.loop_video is True
    assert win2.audio.voice_enabled is False
    assert win2.voice_btn.text() == "SFX Only"
    assert win2.audio.theme == "Gym"
    assert win2.volume_slider.value() == 45
    win2.close()
