"""Tests for centralized structured logging configuration."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pose_pipeline.logging_config import configure_logging


def test_configure_logging_creates_file_and_writes_records(tmp_path: Path) -> None:
    log_file = configure_logging(log_dir=tmp_path, level=logging.INFO)
    assert log_file is not None
    assert log_file.parent == tmp_path

    test_logger = logging.getLogger("pose_pipeline.test_logging")
    test_logger.info("Structured log verification message")

    for handler in logging.getLogger().handlers:
        if isinstance(handler, RotatingFileHandler):
            handler.flush()

    content = log_file.read_text(encoding="utf-8")
    assert "Structured log verification message" in content
    assert "INFO" in content

    # Calling configure_logging again for the same dir should not duplicate handlers
    before_count = len(logging.getLogger().handlers)
    configure_logging(log_dir=tmp_path, level=logging.INFO)
    assert len(logging.getLogger().handlers) == before_count
