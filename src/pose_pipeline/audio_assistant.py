"""Non-blocking sound effects (SFX) and offline TTS voice assistant for Pose Studio."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import io
import logging
import math
import queue
import struct
import sys
import threading
import time
from typing import Any, Literal, Protocol
import wave

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 22050
_MILESTONE_INTERVAL = 5
SOUND_THEMES: tuple[str, ...] = ("Minimal", "Arcade", "Gym")

_MILESTONE_MESSAGES: dict[int, str] = {
    5: "Five reps, great pace!",
    10: "Ten reps, keep going!",
    15: "Fifteen reps, strong form!",
    20: "Twenty reps, awesome work!",
}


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


class AudioBackend(Protocol):
    """Protocol for pluggable SFX and offline TTS playback backends."""

    def play_sfx(self, cue: str) -> None: ...

    def speak(self, text: str) -> None: ...

    def close(self) -> None: ...


class DefaultAudioBackend:
    """Default backend using `winsound` (Windows) for SFX and optional `pyttsx3` for TTS."""

    def __init__(
        self,
        *,
        theme: str = "Minimal",
        volume: float = 0.8,
        rate: int = 185,
    ) -> None:
        self._theme = theme if theme in SOUND_THEMES else "Minimal"
        self._volume = max(0.0, min(1.0, volume))
        self._rate = rate
        self._libraries = _build_theme_libraries()
        self._tts_engine: Any = None
        self._tts_unavailable = False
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
        if self._tts_engine is not None:
            try:
                self._tts_engine.setProperty("volume", self._volume)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to update TTS volume: %s", exc)

    def play_sfx(self, cue: str) -> None:
        lib = self._libraries.get(self._theme, self._libraries["Minimal"])
        wav_data = lib.get(cue)
        if wav_data is None or self._winsound is None or self._volume <= 0.0:
            return
        try:
            scaled = _scale_wav_volume(wav_data, self._volume)
            self._winsound.PlaySound(scaled, self._winsound.SND_MEMORY)
        except RuntimeError as exc:
            logger.debug("SFX playback failed for cue %r: %s", cue, exc)

    def _ensure_tts(self) -> Any:
        if self._tts_unavailable:
            return None
        if self._tts_engine is not None:
            return self._tts_engine
        try:
            import pyttsx3  # type: ignore[import-not-found]

            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            self._tts_engine = engine
            return engine
        except Exception as exc:  # noqa: BLE001
            self._tts_unavailable = True
            logger.info("Offline TTS (pyttsx3) unavailable; continuing with SFX only: %s", exc)
            return None

    def speak(self, text: str) -> None:
        if self._volume <= 0.0:
            return
        engine = self._ensure_tts()
        if engine is None:
            return
        try:
            engine.setProperty("volume", self._volume)
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:  # noqa: BLE001
            logger.debug("TTS playback failed for %r: %s", text, exc)

    def close(self) -> None:
        engine = self._tts_engine
        self._tts_engine = None
        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("TTS engine stop failed: %s", exc)


@dataclass(frozen=True)
class AudioEvent:
    """Queued playback request for the audio worker thread."""

    kind: Literal["sfx", "tts"]
    payload: str


class AudioAssistant:
    """Thread-safe, non-blocking SFX and offline TTS coordinator.

    All audio playback runs on a dedicated daemon thread fed by a bounded queue
    so frame capture, MediaPipe inference, and UI rendering never block.
    """

    def __init__(
        self,
        *,
        muted: bool = False,
        voice_enabled: bool = True,
        sfx_enabled: bool = True,
        volume: float = 0.8,
        theme: str = "Minimal",
        guidance_delay_sec: float = 2.0,
        guidance_cooldown_sec: float = 8.0,
        depth_coaching_delay_sec: float = 2.5,
        tts_cooldown_sec: float = 0.8,
        sfx_cooldown_sec: float = 0.25,
        max_queue_size: int = 12,
        backend: AudioBackend | None = None,
        clock: Callable[[], float] = time.monotonic,
        start_worker: bool = True,
    ) -> None:
        if not (0.0 <= volume <= 1.0):
            raise ValueError("volume must be in [0.0, 1.0].")
        if guidance_delay_sec < 0.0:
            raise ValueError("guidance_delay_sec cannot be negative.")
        if guidance_cooldown_sec < 0.0:
            raise ValueError("guidance_cooldown_sec cannot be negative.")
        if depth_coaching_delay_sec < 0.0:
            raise ValueError("depth_coaching_delay_sec cannot be negative.")
        if tts_cooldown_sec < 0.0:
            raise ValueError("tts_cooldown_sec cannot be negative.")
        if sfx_cooldown_sec < 0.0:
            raise ValueError("sfx_cooldown_sec cannot be negative.")
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")

        self._lock = threading.Lock()
        self._muted = muted
        self._voice_enabled = voice_enabled
        self._sfx_enabled = sfx_enabled
        self._volume = volume
        self._theme = theme if theme in SOUND_THEMES else "Minimal"

        self.guidance_delay_sec = guidance_delay_sec
        self.guidance_cooldown_sec = guidance_cooldown_sec
        self.depth_coaching_delay_sec = depth_coaching_delay_sec
        self.tts_cooldown_sec = tts_cooldown_sec
        self.sfx_cooldown_sec = sfx_cooldown_sec

        self._backend: AudioBackend = backend or DefaultAudioBackend(
            theme=self._theme,
            volume=self._volume,
        )
        self._clock = clock
        self._queue: queue.Queue[AudioEvent | None] = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._closed = False

        # Debouncing & state-tracking fields (guarded by self._lock)
        self._last_event_time: dict[str, float] = {}
        self._last_status: str | None = None
        self._status_since: float | None = None
        self._last_guidance_time: float | None = None
        self._mid_rep_since: float | None = None
        self._last_depth_cue_time: float | None = None
        self._last_reps: int = 0
        self._last_stage: str = "UP"

        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(
                target=self._run,
                name="AudioAssistantWorker",
                daemon=True,
            )
            self._worker.start()

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def voice_enabled(self) -> bool:
        with self._lock:
            return self._voice_enabled

    @property
    def sfx_enabled(self) -> bool:
        with self._lock:
            return self._sfx_enabled

    @property
    def volume(self) -> float:
        with self._lock:
            return self._volume

    @property
    def theme(self) -> str:
        with self._lock:
            return self._theme

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = muted
        if muted:
            self._drain_queue()

    def toggle_mute(self) -> bool:
        """Toggle mute state and return the new `muted` value."""
        with self._lock:
            self._muted = not self._muted
            new_state = self._muted
        if new_state:
            self._drain_queue()
        return new_state

    def set_voice_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._voice_enabled = enabled

    def toggle_voice(self) -> bool:
        """Toggle offline voice assistant and return the new `voice_enabled` value."""
        with self._lock:
            self._voice_enabled = not self._voice_enabled
            return self._voice_enabled

    def set_sfx_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._sfx_enabled = enabled

    def set_volume(self, volume: float) -> None:
        """Set master volume in `[0.0, 1.0]`."""
        clamped = max(0.0, min(1.0, volume))
        with self._lock:
            self._volume = clamped
        if hasattr(self._backend, "set_volume"):
            self._backend.set_volume(clamped)  # type: ignore[attr-defined]

    def set_theme(self, theme: str) -> None:
        """Switch sound theme ('Minimal', 'Arcade', 'Gym')."""
        if theme not in SOUND_THEMES:
            return
        with self._lock:
            self._theme = theme
        if hasattr(self._backend, "set_theme"):
            self._backend.set_theme(theme)  # type: ignore[attr-defined]
        self.enqueue_sfx("switch", cooldown_sec=0.0)

    def enqueue_sfx(self, cue: str, *, cooldown_sec: float | None = None) -> bool:
        """Queue an SFX cue if unmuted, SFX enabled, volume > 0, and not within cooldown."""
        cd = self.sfx_cooldown_sec if cooldown_sec is None else cooldown_sec
        now = self._clock()
        with self._lock:
            if self._closed or self._muted or not self._sfx_enabled or self._volume <= 0.0:
                return False
            key = f"sfx:{cue}"
            prev = self._last_event_time.get(key)
            if prev is not None and (now - prev) < cd:
                return False
            self._last_event_time[key] = now
        return self._put_nonblocking(AudioEvent(kind="sfx", payload=cue))

    def enqueue_tts(
        self,
        text: str,
        *,
        key: str | None = None,
        cooldown_sec: float | None = None,
    ) -> bool:
        """Queue a TTS phrase if unmuted, voice enabled, volume > 0, and not within cooldown."""
        cleaned = text.strip()
        if not cleaned:
            return False
        cd = self.tts_cooldown_sec if cooldown_sec is None else cooldown_sec
        now = self._clock()
        with self._lock:
            if self._closed or self._muted or not self._voice_enabled or self._volume <= 0.0:
                return False
            dedupe_key = f"tts:{key or cleaned}"
            prev = self._last_event_time.get(dedupe_key)
            if prev is not None and (now - prev) < cd:
                return False
            self._last_event_time[dedupe_key] = now
        return self._put_nonblocking(AudioEvent(kind="tts", payload=cleaned))

    def notify_rep_state(self, reps: int, stage: str) -> None:
        """Trigger SFX and voice announcements on stage transitions and completed reps."""
        with self._lock:
            prev_reps = self._last_reps
            prev_stage = self._last_stage
            self._last_reps = reps
            self._last_stage = stage
            if stage == "DOWN" or reps > prev_reps:
                self._mid_rep_since = None

        if reps > prev_reps:
            if reps % _MILESTONE_INTERVAL == 0:
                self.enqueue_sfx("milestone", cooldown_sec=0.0)
                phrase = _MILESTONE_MESSAGES.get(reps, f"{reps} reps, keep going!")
                self.enqueue_tts(phrase, key="rep_count", cooldown_sec=0.2)
            else:
                self.enqueue_sfx("rep", cooldown_sec=0.0)
                self.enqueue_tts(str(reps), key="rep_count", cooldown_sec=0.2)
        elif prev_stage == "UP" and stage == "DOWN":
            self.enqueue_sfx("down")

    def notify_form_depth(
        self,
        angle_deg: float | None,
        stage: str,
        *,
        down_threshold: float,
        up_threshold: float,
    ) -> None:
        """Coach the user if they pause halfway down without reaching `down_threshold`."""
        now = self._clock()
        should_coach = False

        with self._lock:
            if angle_deg is None or stage != "UP":
                self._mid_rep_since = None
                return

            in_mid_zone = down_threshold <= angle_deg <= (up_threshold - 15.0)
            if not in_mid_zone:
                self._mid_rep_since = None
                return

            if self._mid_rep_since is None:
                self._mid_rep_since = now
                return

            if (now - self._mid_rep_since) >= self.depth_coaching_delay_sec and (
                self._last_depth_cue_time is None
                or (now - self._last_depth_cue_time) >= self.guidance_cooldown_sec
            ):
                self._last_depth_cue_time = now
                should_coach = True

        if should_coach:
            self.enqueue_tts("Go a bit lower for a full rep.", key="form_depth", cooldown_sec=0.0)

    def notify_status(self, status_label: str) -> None:
        """Track pose status transitions and speak framing guidance after sustained absence."""
        normalized = status_label.strip().upper()
        now = self._clock()
        emit_pose_detected = False
        guidance_text: str | None = None

        with self._lock:
            prev_status = self._last_status
            if normalized != prev_status:
                self._last_status = normalized
                self._status_since = now
                if normalized == "POSE DETECTED" and prev_status is not None:
                    emit_pose_detected = True
            elif self._status_since is None:
                self._status_since = now
            else:
                elapsed = now - self._status_since
                if elapsed >= self.guidance_delay_sec and (
                    self._last_guidance_time is None
                    or (now - self._last_guidance_time) >= self.guidance_cooldown_sec
                ):
                    if normalized.startswith("FACE ONLY"):
                        guidance_text = "Step back so your full body is visible."
                        self._last_guidance_time = now
                    elif normalized == "NO POSE":
                        guidance_text = "No pose detected. Move into the frame."
                        self._last_guidance_time = now

        if emit_pose_detected:
            self.enqueue_sfx("pose_detected", cooldown_sec=1.0)
        if guidance_text is not None:
            self.enqueue_sfx("alert", cooldown_sec=self.guidance_cooldown_sec)
            self.enqueue_tts(guidance_text, key="guidance", cooldown_sec=self.guidance_cooldown_sec)

    def notify_countdown(self) -> None:
        """Enqueue a non-blocking 3-2-1-GO countdown sequence."""
        for label in ("3", "2", "1"):
            self.enqueue_sfx("countdown_beep", cooldown_sec=0.0)
            self.enqueue_tts(label, key=f"cd_{label}", cooldown_sec=0.0)
        self.enqueue_sfx("countdown_go", cooldown_sec=0.0)
        self.enqueue_tts("Go!", key="cd_go", cooldown_sec=0.0)

    def notify_source_changed(self, new_source: int | str) -> None:
        """Play a click and announce switching between live camera and video file."""
        with self._lock:
            self._last_reps = 0
            self._last_stage = "UP"
            self._mid_rep_since = None
        self.enqueue_sfx("switch", cooldown_sec=0.0)
        phrase = "Switched to live camera." if isinstance(new_source, int) else "Video loaded."
        self.enqueue_tts(phrase, key="source_switch", cooldown_sec=0.4)

    def notify_exercise_changed(self, exercise: str) -> None:
        """Announce an exercise switch and reset internal rep/stage tracking."""
        with self._lock:
            self._last_reps = 0
            self._last_stage = "UP"
            self._mid_rep_since = None
        label = "curls" if exercise == "curl" else "squats"
        self.enqueue_tts(f"Switched to {label}.", key="exercise_switch", cooldown_sec=0.5)

    def notify_reps_reset(self, *, previous_reps: int = 0, exercise: str = "squat") -> None:
        """Confirm rep counter reset and announce session summary if reps were completed."""
        with self._lock:
            self._last_reps = 0
            self._last_stage = "UP"
            self._mid_rep_since = None
        self.enqueue_sfx("down", cooldown_sec=0.0)
        if previous_reps > 0:
            self.notify_session_summary(previous_reps, exercise)
        else:
            self.enqueue_tts("Reps reset.", key="reps_reset", cooldown_sec=0.5)

    def notify_session_summary(self, reps: int, exercise: str) -> None:
        """Announce total completed reps for the session."""
        if reps <= 0:
            return
        noun = "rep" if reps == 1 else "reps"
        ex_label = "curls" if exercise == "curl" else "squats"
        self.enqueue_tts(
            f"Session complete. {reps} {noun} of {ex_label}.",
            key="session_summary",
            cooldown_sec=0.5,
        )

    def notify_error(self, message: str) -> None:
        """Play a soft alert for stream or pipeline errors without spamming."""
        self.enqueue_sfx("alert", cooldown_sec=3.0)
        logger.debug("AudioAssistant notified of error: %s", message)

    def _put_nonblocking(self, event: AudioEvent) -> bool:
        try:
            self._queue.put_nowait(event)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(event)
                return True
            except queue.Full:
                return False

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                event = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                if event is None or self._stop_event.is_set():
                    break

                if self.muted:
                    continue

                if event.kind == "sfx" and self.sfx_enabled:
                    self._backend.play_sfx(event.payload)
                elif event.kind == "tts" and self.voice_enabled:
                    self._backend.speak(event.payload)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Wait until all currently queued audio events have been processed."""
        self._queue.join()

    def close(self, timeout: float = 2.0) -> None:
        """Stop the background audio thread and release backend resources idempotently."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        self._stop_event.set()
        self._drain_queue()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        self._backend.close()

    def __enter__(self) -> AudioAssistant:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
