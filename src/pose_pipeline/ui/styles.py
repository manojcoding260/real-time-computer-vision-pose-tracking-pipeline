"""Visual design tokens, QSS stylesheets, and font helpers for Pose Studio."""

from __future__ import annotations

from PySide6.QtGui import QFont

UI_FONT_FAMILIES: list[str] = ["Segoe UI", "Inter", "Helvetica Neue", "Arial"]

WINDOW_STYLE = "background-color: #0B0D10; color: #F5F7FA;"
VIDEO_CANVAS_STYLE = (
    "background-color: #11141A; border-radius: 18px; border: 1px solid rgba(255,255,255,0.08);"
)
GLASS_CARD_STYLE = """
GlassCard {
    background-color: rgba(24, 27, 33, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
}
"""
BUTTON_STYLE = """
QPushButton {
    background-color: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 8px;
    padding: 7px 9px;
    font-weight: 600;
}
QPushButton:hover { background-color: rgba(255, 255, 255, 0.18); }
"""
REP_CAPTION_STYLE = "color: #8E95A2; font-size: 11px; letter-spacing: 1px;"
SUBTLE_LABEL_STYLE = "color: #8E95A2; font-size: 11px;"
ANGLES_LABEL_STYLE = "color: #C7D0DC; font-size: 12px;"

STATUS_PILL_DEFAULT_STYLE = (
    "padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,0.08); font-weight: 600;"
)
STATUS_PILL_ERROR_STYLE = (
    "padding: 6px 12px; border-radius: 999px; color: #FF453A; background: rgba(255,69,58,0.16); font-weight: 600;"
)


def status_pill_style(status: str) -> str:
    """Return semantic pill stylesheet for a pose detection status label."""
    if status == "POSE DETECTED":
        return (
            "padding: 6px 12px; border-radius: 999px; color: #30D158; "
            "background: rgba(48,209,88,0.16); font-weight: 600;"
        )
    if status.startswith("FACE ONLY"):
        return (
            "padding: 6px 12px; border-radius: 999px; color: #64D2FF; "
            "background: rgba(100,210,255,0.16); font-weight: 600;"
        )
    return (
        "padding: 6px 12px; border-radius: 999px; color: #FF9F0A; "
        "background: rgba(255,159,10,0.16); font-weight: 600;"
    )


def ui_font(point_size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Create a cross-platform sans-serif font with reliable fallbacks."""
    font = QFont()
    font.setFamilies(UI_FONT_FAMILIES)
    font.setPointSize(point_size)
    font.setWeight(weight)
    return font
