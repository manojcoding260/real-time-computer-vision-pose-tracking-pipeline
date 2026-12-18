"""Centralized structured logging configuration for Pose Studio."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

DEFAULT_LOG_DIR: Path = Path.home() / ".pose_studio" / "logs"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(
    *,
    log_dir: Path | None = None,
    level: int = logging.INFO,
) -> Path | None:
    """Configure root console and rotating file logging.

    Returns the log file path if file logging was initialized, or None if only
    console logging could be attached.
    """
    root = logging.getLogger()
    root.setLevel(level)

    formatter = logging.Formatter(LOG_FORMAT)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root.handlers):
        console = logging.StreamHandler()
        console.setLevel(level)
        console.setFormatter(formatter)
        root.addHandler(console)

    target_dir = log_dir or DEFAULT_LOG_DIR
    log_file = target_dir / "pose_studio.log"

    # Avoid attaching duplicate file handlers for the same path
    for handler in root.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_file:
            return log_file

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
        return log_file
    except OSError as exc:
        root.warning("Could not initialize file logging at %s: %s", log_file, exc)
        return None
