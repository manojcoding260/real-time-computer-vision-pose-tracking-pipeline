"""Reusable UI widgets and factories for Pose Studio."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QDoubleSpinBox, QFrame, QPushButton, QWidget

from pose_pipeline.ui.styles import BUTTON_STYLE, GLASS_CARD_STYLE


class GlassCard(QFrame):
    """Translucent card container."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(GLASS_CARD_STYLE)


def make_roi_spinbox(initial: float, on_change: Callable[[], None]) -> QDoubleSpinBox:
    """Create a normalized `[0.0, 1.0]` ROI coordinate spinbox."""
    spin = QDoubleSpinBox()
    spin.setRange(0.0, 1.0)
    spin.setSingleStep(0.05)
    spin.setDecimals(2)
    spin.setValue(initial)
    spin.valueChanged.connect(on_change)
    return spin


def make_action_button(label: str, on_click: Callable[[], None]) -> QPushButton:
    """Create a styled action button connected to `on_click`."""
    btn = QPushButton(label)
    btn.setStyleSheet(BUTTON_STYLE)
    btn.clicked.connect(on_click)
    return btn
