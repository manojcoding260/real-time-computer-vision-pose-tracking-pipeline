"""Audio subpackage: synthesized SFX, offline TTS, and background assistant worker."""

from pose_pipeline.audio.assistant import (
    AudioAssistant,
    AudioBackend,
    AudioEvent,
    DefaultAudioBackend,
)
from pose_pipeline.audio.sfx import SOUND_THEMES, SfxPlayer, _default_sfx_library
from pose_pipeline.audio.tts import TtsSpeaker

__all__ = [
    "AudioAssistant",
    "AudioBackend",
    "AudioEvent",
    "DefaultAudioBackend",
    "SOUND_THEMES",
    "SfxPlayer",
    "TtsSpeaker",
    "_default_sfx_library",
]
