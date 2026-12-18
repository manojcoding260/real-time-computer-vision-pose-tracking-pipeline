"""UI tests for PoseStudioWindow settings persistence and controls."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from pose_pipeline.ui.studio_window import PoseStudioWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def test_studio_window_persists_settings_and_handles_controls(tmp_path: Path) -> None:
    _get_app()
    ini_path = str(tmp_path / "settings.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)

    win = PoseStudioWindow(settings=settings, auto_start=False)
    win.exercise_combo.setCurrentText("curl")
    win.width_combo.setCurrentText("640")
    win._on_toggle_roi()
    win._on_error("Simulated camera error")
    assert win.status_pill.text() == "STREAM ERROR"
    win.close()

    # Re-open with the same QSettings file and verify persistence
    settings2 = QSettings(ini_path, QSettings.Format.IniFormat)
    win2 = PoseStudioWindow(settings=settings2, auto_start=False)
    assert win2.config.exercise == "curl"
    assert win2.config.target_width == 640
    assert win2.config.draw_roi is False
    win2.close()
