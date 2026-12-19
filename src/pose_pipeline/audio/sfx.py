"""In-memory WAV tone synthesis, sound themes, and SFX playback backend."""

from __future__ import annotations

import io
import logging
import math
import struct
import sys
from typing import Any, Literal
import wave

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 22050
SOUND_THEMES: tuple[str, ...] = ("Minimal", "Arcade", "Gym")


def _build_wav_sequence(
    notes: list[tuple[float, int]],
    *,
    volume: float = 0.32,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    fade_ms: int = 8,
    waveform: Literal["sine", "square", "triangle"] = "sine",
) -> bytes:
    """Generate an in-memory 16-bit mono PCM WAV for `(freq_hz, duration_ms)` notes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)

        frames = bytearray()
        fade_samples = max(1, int(sample_rate * fade_ms / 1000))

        for freq_hz, duration_ms in notes:
            num_samples = max(1, int(sample_rate * duration_ms / 1000))
            for i in range(num_samples):
                env = 1.0
                if i < fade_samples:
                    env = i / fade_samples
                elif i >= num_samples - fade_samples:
                    env = (num_samples - 1 - i) / fade_samples

                phase = 2.0 * math.pi * freq_hz * i / sample_rate
                if waveform == "square":
                    raw = 0.6 if math.sin(phase) >= 0.0 else -0.6
                elif waveform == "triangle":
                    raw = (2.0 / math.pi) * math.asin(math.sin(phase))
                else:
                    raw = math.sin(phase)

                sample = volume * env * raw
                pcm = max(-32767, min(32767, int(sample * 32767)))
                frames.extend(struct.pack("<h", pcm))

        wav.writeframes(bytes(frames))
    return buf.getvalue()


def _scale_wav_volume(wav_bytes: bytes, volume: float) -> bytes:
    """Return a copy of 16-bit mono PCM WAV bytes scaled by `volume` in [0.0, 1.0]."""
    clamped = max(0.0, min(1.0, volume))
    if abs(clamped - 1.0) < 1e-4:
        return wav_bytes
    header_len = 44
    if len(wav_bytes) <= header_len:
        return wav_bytes
    header = wav_bytes[:header_len]
    pcm = wav_bytes[header_len:]
    count = len(pcm) // 2
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])
    scaled = struct.pack(
        f"<{count}h",
        *(max(-32767, min(32767, int(s * clamped))) for s in samples),
    )
    return header + scaled


def _build_theme_libraries() -> dict[str, dict[str, bytes]]:
    """Pre-synthesize lightweight WAV cue libraries for each sound theme."""
    return {
        "Minimal": {
            "rep": _build_wav_sequence([(587.33, 60), (880.0, 100)], volume=0.35),
            "milestone": _build_wav_sequence(
                [(523.25, 60), (659.25, 60), (783.99, 60), (1046.5, 130)], volume=0.38
            ),
            "down": _build_wav_sequence([(392.0, 40)], volume=0.22),
            "countdown_beep": _build_wav_sequence([(523.25, 70)], volume=0.28),
            "countdown_go": _build_wav_sequence([(1046.5, 140)], volume=0.36),
            "switch": _build_wav_sequence([(740.0, 32)], volume=0.22),
            "pose_detected": _build_wav_sequence([(659.25, 45), (880.0, 65)], volume=0.24),
            "alert": _build_wav_sequence([(420.0, 80), (310.0, 110)], volume=0.26),
        },
        "Arcade": {
            "rep": _build_wav_sequence(
                [(659.25, 50), (987.77, 55), (1318.5, 90)], volume=0.32, waveform="square"
            ),
            "milestone": _build_wav_sequence(
                [(523.25, 55), (659.25, 55), (783.99, 55), (1046.5, 65), (1318.5, 120)],
                volume=0.34,
                waveform="square",
            ),
            "down": _build_wav_sequence([(330.0, 40)], volume=0.22, waveform="square"),
            "countdown_beep": _build_wav_sequence([(440.0, 65)], volume=0.26, waveform="square"),
            "countdown_go": _build_wav_sequence([(880.0, 130)], volume=0.34, waveform="square"),
            "switch": _build_wav_sequence([(1046.5, 28)], volume=0.20, waveform="square"),
            "pose_detected": _build_wav_sequence(
                [(523.25, 40), (783.99, 60)], volume=0.24, waveform="square"
            ),
            "alert": _build_wav_sequence(
                [(293.66, 75), (220.0, 110)], volume=0.26, waveform="square"
            ),
        },
        "Gym": {
            "rep": _build_wav_sequence(
                [(440.0, 55), (659.25, 110)], volume=0.40, waveform="triangle"
            ),
            "milestone": _build_wav_sequence(
                [(440.0, 60), (554.37, 60), (659.25, 60), (880.0, 150)],
                volume=0.44,
                waveform="triangle",
            ),
            "down": _build_wav_sequence([(260.0, 50)], volume=0.28, waveform="triangle"),
            "countdown_beep": _build_wav_sequence([(493.88, 80)], volume=0.34, waveform="triangle"),
            "countdown_go": _build_wav_sequence([(987.77, 170)], volume=0.44, waveform="triangle"),
            "switch": _build_wav_sequence([(587.33, 35)], volume=0.26, waveform="triangle"),
            "pose_detected": _build_wav_sequence(
                [(440.0, 50), (587.33, 75)], volume=0.28, waveform="triangle"
            ),
            "alert": _build_wav_sequence(
                [(349.23, 90), (261.63, 120)], volume=0.32, waveform="triangle"
            ),
        },
    }


def _default_sfx_library() -> dict[str, bytes]:
    """Return the default ('Minimal') WAV cue library."""
    return _build_theme_libraries()["Minimal"]


class SfxPlayer:
    """Plays in-memory WAV cues using `winsound` on Windows with safe no-op fallback."""

    def __init__(self, *, theme: str = "Minimal", volume: float = 0.8) -> None:
        self._theme = theme if theme in SOUND_THEMES else "Minimal"
        self._volume = max(0.0, min(1.0, volume))
        self._libraries = _build_theme_libraries()
        self._winsound: Any = None
        if sys.platform == "win32":
            try:
                import winsound

                self._winsound = winsound
            except ImportError:
                self._winsound = None

    def set_theme(self, theme: str) -> None:
        if theme in self._libraries:
            self._theme = theme

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, volume))

    def play(self, cue: str) -> None:
        lib = self._libraries.get(self._theme, self._libraries["Minimal"])
        wav_data = lib.get(cue)
        if wav_data is None or self._winsound is None or self._volume <= 0.0:
            return
        try:
            scaled = _scale_wav_volume(wav_data, self._volume)
            self._winsound.PlaySound(scaled, self._winsound.SND_MEMORY)
        except RuntimeError as exc:
            logger.debug("SFX playback failed for cue %r: %s", cue, exc)
