"""Deterministic unit tests for AudioAssistant SFX, TTS, debouncing, mute, and shutdown."""

from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from pose_pipeline.audio_assistant import AudioAssistant, _default_sfx_library
from pose_pipeline.ui.studio_window import PoseStudioWindow


class FakeAudioBackend:
    """In-memory mock audio backend that records SFX cues and TTS phrases."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sfx: list[str] = []
        self.tts: list[str] = []
        self.closed_count = 0

    def play_sfx(self, cue: str) -> None:
        with self.lock:
            self.sfx.append(cue)

    def speak(self, text: str) -> None:
        with self.lock:
            self.tts.append(text)

    def close(self) -> None:
        with self.lock:
            self.closed_count += 1


class FakeClock:
    """Controllable monotonic clock for deterministic cooldown testing."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _flush_worker(assistant: AudioAssistant) -> None:
    """Wait for queued audio events to finish before shutting down."""
    assistant.flush()
    assistant.close()


def test_default_sfx_library_produces_valid_wav_bytes() -> None:
    lib = _default_sfx_library()
    for cue in ("rep", "milestone", "down", "pose_detected", "alert"):
        assert cue in lib
        assert lib[cue].startswith(b"RIFF")
        assert b"WAVE" in lib[cue][:16]


def test_rep_and_milestone_triggers() -> None:
    backend = FakeAudioBackend()
    clock = FakeClock()
    with AudioAssistant(backend=backend, clock=clock) as assistant:
        assistant.notify_rep_state(0, "DOWN")
        clock.advance(0.5)
        assistant.notify_rep_state(1, "UP")
        clock.advance(0.5)
        assistant.notify_rep_state(5, "UP")
        assistant.flush()

    assert "down" in backend.sfx
    assert "rep" in backend.sfx
    assert "milestone" in backend.sfx
    assert "1" in backend.tts
    assert any("Five reps" in msg for msg in backend.tts)
    assert backend.closed_count == 1


def test_status_guidance_delay_and_cooldown_debouncing() -> None:
    backend = FakeAudioBackend()
    clock = FakeClock()
    with AudioAssistant(
        backend=backend,
        clock=clock,
        guidance_delay_sec=2.0,
        guidance_cooldown_sec=8.0,
    ) as assistant:
        assistant.notify_status("FACE ONLY (STEP BACK)")
        clock.advance(1.5)
        assistant.notify_status("FACE ONLY (STEP BACK)")
        assert not backend.tts  # Not yet 2.0s

        clock.advance(0.6)  # 2.1s total
        assistant.notify_status("FACE ONLY (STEP BACK)")

        # Within 8s cooldown: should NOT repeat
        clock.advance(3.0)
        assistant.notify_status("FACE ONLY (STEP BACK)")

        # Transition back to POSE DETECTED
        clock.advance(1.0)
        assistant.notify_status("POSE DETECTED")
        assistant.flush()

    assert len([m for m in backend.tts if "Step back" in m]) == 1
    assert "alert" in backend.sfx
    assert "pose_detected" in backend.sfx


def test_mute_blocks_playback_and_toggle_mute() -> None:
    backend = FakeAudioBackend()
    clock = FakeClock()
    with AudioAssistant(backend=backend, clock=clock, muted=True) as assistant:
        assert not assistant.enqueue_sfx("rep")
        assert not assistant.enqueue_tts("1")
        assert assistant.toggle_mute() is False
        assert assistant.enqueue_sfx("rep")
        assert assistant.enqueue_tts("1")
        assistant.flush()

    assert backend.sfx == ["rep"]
    assert backend.tts == ["1"]


def test_exercise_switch_reset_and_idempotent_close() -> None:
    backend = FakeAudioBackend()
    clock = FakeClock()
    assistant = AudioAssistant(backend=backend, clock=clock)
    assistant.notify_exercise_changed("curl")
    clock.advance(1.0)
    assistant.notify_reps_reset()
    _flush_worker(assistant)
    assistant.close()  # Idempotent

    assert any("curl" in msg for msg in backend.tts)
    assert any("reset" in msg.lower() for msg in backend.tts)
    assert "down" in backend.sfx
    assert backend.closed_count == 1


def test_studio_window_mute_button_and_persistence(tmp_path: Path) -> None:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])

    ini_path = str(tmp_path / "audio_ui.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)
    backend = FakeAudioBackend()
    audio = AudioAssistant(backend=backend, start_worker=False)

    win = PoseStudioWindow(settings=settings, auto_start=False, audio=audio)
    assert win.mute_btn.text() == "Mute"
    win._on_toggle_mute()
    assert win.mute_btn.text() == "Unmute"
    assert audio.muted is True
    win.close()

    # Re-open and verify muted preference persisted
    settings2 = QSettings(ini_path, QSettings.Format.IniFormat)
    win2 = PoseStudioWindow(settings=settings2, auto_start=False)
    assert win2.audio.muted is True
    assert win2.mute_btn.text() == "Unmute"
    win2.close()
    audio.close()


def test_themes_volume_countdown_source_switch_depth_and_summary() -> None:
    backend = FakeAudioBackend()
    clock = FakeClock()
    with AudioAssistant(backend=backend, clock=clock, depth_coaching_delay_sec=2.0) as assistant:
        assistant.set_theme("Arcade")
        assert assistant.theme == "Arcade"

        # Volume 0 silences playback
        assistant.set_volume(0.0)
        assert not assistant.enqueue_sfx("rep")
        assistant.set_volume(0.7)

        assistant.notify_source_changed("workout.mp4")
        clock.advance(1.0)
        assistant.notify_source_changed(0)
        assistant.flush()
        clock.advance(1.0)

        assistant.notify_countdown()
        clock.advance(1.0)

        # Depth coaching: pause halfway down for >= 2.0s
        assistant.notify_form_depth(120.0, "UP", down_threshold=95.0, up_threshold=160.0)
        clock.advance(2.2)
        assistant.notify_form_depth(118.0, "UP", down_threshold=95.0, up_threshold=160.0)
        clock.advance(1.0)

        assistant.notify_reps_reset(previous_reps=4, exercise="curl")
        assistant.flush()

    assert "switch" in backend.sfx
    assert "countdown_beep" in backend.sfx
    assert "countdown_go" in backend.sfx
    assert any("Video loaded" in m for m in backend.tts)
    assert any("live camera" in m for m in backend.tts)
    assert any("lower" in m.lower() for m in backend.tts)
    assert any("4 reps of curls" in m.lower() for m in backend.tts)
