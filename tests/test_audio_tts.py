"""Unit tests for Windows COM initialization/teardown and TtsSpeaker fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from pose_pipeline.audio.tts import TtsSpeaker, init_thread_com, uninit_thread_com


def test_init_thread_com_handles_s_ok_s_false_and_rpc_e_changed_mode() -> None:
    fake_ole32 = MagicMock()
    fake_windll = SimpleNamespace(ole32=fake_ole32)

    with (
        patch("pose_pipeline.audio.tts.sys.platform", "win32"),
        patch("pose_pipeline.audio.tts.ctypes", SimpleNamespace(windll=fake_windll)),
    ):
        # S_OK (0) -> returns ole32 and uninit calls CoUninitialize
        fake_ole32.CoInitialize.return_value = 0
        handle = init_thread_com()
        assert handle is fake_ole32
        uninit_thread_com(handle)
        fake_ole32.CoUninitialize.assert_called_once()

        # S_FALSE (1) -> returns ole32 and uninit calls CoUninitialize
        fake_ole32.reset_mock()
        fake_ole32.CoInitialize.return_value = 1
        handle = init_thread_com()
        assert handle is fake_ole32
        uninit_thread_com(handle)
        fake_ole32.CoUninitialize.assert_called_once()

        # RPC_E_CHANGED_MODE (-2147417850) -> returns None; CoUninitialize NOT called
        fake_ole32.reset_mock()
        fake_ole32.CoInitialize.return_value = -2147417850
        handle = init_thread_com()
        assert handle is None
        uninit_thread_com(handle)
        fake_ole32.CoUninitialize.assert_not_called()


def test_init_thread_com_noop_on_linux() -> None:
    with patch("pose_pipeline.audio.tts.sys.platform", "linux"):
        assert init_thread_com() is None


def test_tts_speaker_handles_zero_volume_and_missing_pyttsx3() -> None:
    speaker = TtsSpeaker(volume=0.0)
    speaker.speak("Silent")  # Should return immediately without importing pyttsx3

    speaker.set_volume(0.8)
    with patch.dict("sys.modules", {"pyttsx3": None}):
        speaker.speak("Fallback")
    speaker.close()
