"""Non-blocking SFX and offline TTS coordinator with bounded drop-oldest queue."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import queue
import threading
import time
from typing import Literal, Protocol

from pose_pipeline.audio.sfx import SOUND_THEMES, SfxPlayer
from pose_pipeline.audio.tts import TtsSpeaker, init_thread_com, uninit_thread_com

logger = logging.getLogger(__name__)

_MILESTONE_INTERVAL = 5
_MILESTONE_MESSAGES: dict[int, str] = {
    5: "Five reps, great pace!",
    10: "Ten reps, keep going!",
    15: "Fifteen reps, strong form!",
    20: "Twenty reps, awesome work!",
}


class AudioBackend(Protocol):
    """Protocol for pluggable SFX and offline TTS playback backends."""

    def play_sfx(self, cue: str) -> None: ...

    def speak(self, text: str) -> None: ...

    def close(self) -> None: ...


class DefaultAudioBackend:
    """Default backend combining `SfxPlayer` (in-memory WAV) and `TtsSpeaker` (`pyttsx3`)."""

    def __init__(
        self,
        *,
        theme: str = "Minimal",
        volume: float = 0.8,
        rate: int = 185,
    ) -> None:
        self._sfx = SfxPlayer(theme=theme, volume=volume)
        self._tts = TtsSpeaker(rate=rate, volume=volume)

    def set_theme(self, theme: str) -> None:
        self._sfx.set_theme(theme)

    def set_volume(self, volume: float) -> None:
        self._sfx.set_volume(volume)
        self._tts.set_volume(volume)

    def play_sfx(self, cue: str) -> None:
        self._sfx.play(cue)

    def speak(self, text: str) -> None:
        self._tts.speak(text)

    def close(self) -> None:
        self._tts.close()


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
        ole32 = init_thread_com()
        try:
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
        finally:
            uninit_thread_com(ole32)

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
