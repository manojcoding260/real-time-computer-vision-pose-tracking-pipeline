"""Backwards-compatible re-export shim for `pose_pipeline.audio`."""

from pose_pipeline.audio import (
    AudioAssistant,
    AudioBackend,
    AudioEvent,
    DefaultAudioBackend,
    SOUND_THEMES,
    SfxPlayer,
    TtsSpeaker,
    _default_sfx_library,
)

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
