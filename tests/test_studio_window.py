"""UI and worker concurrency tests for PoseStudioWindow and PipelineWorker."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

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
