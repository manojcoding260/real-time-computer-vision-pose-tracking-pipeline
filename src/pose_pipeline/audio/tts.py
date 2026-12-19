"""Optional offline TTS wrapper (`pyttsx3`) with Windows COM lifecycle helpers."""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)


def init_thread_com() -> Any | None:
    """Initialize COM on Windows worker threads without requiring `pywin32`.

    Returns the `ole32` library handle when `CoUninitialize()` should be called
    on thread exit, or `None` on non-Windows platforms / when already skipped.
    """
    if sys.platform != "win32":
        return None
    windll: Any = getattr(ctypes, "windll", None)
    ole32: Any = getattr(windll, "ole32", None) if windll is not None else None
    if ole32 is None:
        return None
    try:
        hr = ole32.CoInitialize(None)
        if hr in (0, 1):  # S_OK or S_FALSE
            return ole32
    except OSError as exc:
        logger.debug("COM initialization skipped: %s", exc)
    return None


def uninit_thread_com(ole32: Any | None) -> None:
    """Safely uninitialize COM on Windows worker threads."""
    if ole32 is None:
        return
    try:
        ole32.CoUninitialize()
    except OSError as exc:
        logger.debug("COM uninitialization failed: %s", exc)


class TtsSpeaker:
    """Lazy offline `pyttsx3` speaker with headless/missing-package fallback."""

    def __init__(self, *, rate: int = 185, volume: float = 0.8) -> None:
        self._rate = rate
        self._volume = max(0.0, min(1.0, volume))
        self._engine: Any = None
        self._unavailable = False

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, volume))
        if self._engine is not None:
            try:
                self._engine.setProperty("volume", self._volume)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to update TTS volume: %s", exc)

    def _ensure_engine(self) -> Any:
        if self._unavailable:
            return None
        if self._engine is not None:
            return self._engine
        try:
            import pyttsx3  # type: ignore[import-not-found]

            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            self._engine = engine
            return engine
        except Exception as exc:  # noqa: BLE001
            self._unavailable = True
            logger.info("Offline TTS (pyttsx3) unavailable; continuing with SFX only: %s", exc)
            return None

    def speak(self, text: str) -> None:
        if self._volume <= 0.0:
            return
        engine = self._ensure_engine()
        if engine is None:
            return
        try:
            engine.setProperty("volume", self._volume)
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:  # noqa: BLE001
            logger.debug("TTS playback failed for %r: %s", text, exc)

    def close(self) -> None:
        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("TTS engine stop failed: %s", exc)
