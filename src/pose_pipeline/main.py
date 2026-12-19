"""End-to-end real-time pose tracking pipeline entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from types import TracebackType

from pose_pipeline.logging_config import configure_logging
from pose_pipeline.ui.studio_window import main as studio_main

logger = logging.getLogger(__name__)


def _handle_uncaught_exception(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_traceback: TracebackType | None,
) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.critical("Uncaught application exception", exc_info=(exc_type, exc_value, exc_traceback))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pose Studio")
    parser.add_argument("--mute", action="store_true", help="Start with all audio muted.")
    parser.add_argument("--no-voice", action="store_true", help="Disable offline TTS voice cues.")
    parser.add_argument("--no-sfx", action="store_true", help="Disable sound effect cues.")
    parser.add_argument(
        "--volume",
        type=int,
        default=None,
        help="Master audio volume from 0 to 100.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    configure_logging()
    sys.excepthook = _handle_uncaught_exception
    volume = None if args.volume is None else max(0, min(100, args.volume)) / 100.0
    logger.info("Starting Pose Studio")
    return studio_main(
        muted=True if args.mute else None,
        voice_enabled=False if args.no_voice else None,
        sfx_enabled=not args.no_sfx,
        volume=volume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
