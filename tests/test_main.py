"""Unit tests for the application entry point and CLI argument parsing."""

from __future__ import annotations

import logging
import sys
from unittest.mock import MagicMock, patch

import pytest

from pose_pipeline.main import _build_parser, _handle_uncaught_exception, main


def test_build_parser_defaults() -> None:
    args = _build_parser().parse_args([])
    assert args.mute is False
    assert args.no_voice is False
    assert args.no_sfx is False
    assert args.volume is None


def test_build_parser_audio_flags() -> None:
    args = _build_parser().parse_args(["--mute", "--no-voice", "--no-sfx", "--volume", "65"])
    assert args.mute is True
    assert args.no_voice is True
    assert args.no_sfx is True
    assert args.volume == 65


@patch("pose_pipeline.main.configure_logging")
@patch("pose_pipeline.main.studio_main", return_value=0)
def test_main_passes_normalized_args_and_clamps_volume(
    mock_studio: MagicMock, mock_logging: MagicMock
) -> None:
    with patch.object(sys, "argv", ["main.py", "--mute", "--no-voice", "--no-sfx", "--volume", "150"]):
        assert main() == 0
    mock_logging.assert_called_once()
    mock_studio.assert_called_once_with(
        muted=True,
        voice_enabled=False,
        sfx_enabled=False,
        volume=1.0,
    )

    mock_studio.reset_mock()
    with patch.object(sys, "argv", ["main.py", "--volume", "-20"]):
        assert main() == 0
    mock_studio.assert_called_once_with(
        muted=None,
        voice_enabled=None,
        sfx_enabled=True,
        volume=0.0,
    )


def test_handle_uncaught_exception_logs_critical(caplog: pytest.LogCaptureFixture) -> None:
    exc = RuntimeError("boom")
    with caplog.at_level(logging.CRITICAL):
        _handle_uncaught_exception(RuntimeError, exc, None)
    assert "Uncaught application exception" in caplog.text


def test_handle_uncaught_exception_delegates_keyboard_interrupt() -> None:
    exc = KeyboardInterrupt()
    with patch.object(sys, "__excepthook__") as mock_hook:
        _handle_uncaught_exception(KeyboardInterrupt, exc, None)
    mock_hook.assert_called_once_with(KeyboardInterrupt, exc, None)
