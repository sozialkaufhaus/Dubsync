"""Extension hooks for future Audio-Ducking, Speaker-Detection, and custom filters."""

from app.extensions.audio_ducking import AudioDuckerHook
from app.extensions.audio_pitch import AudioPitchHook
from app.extensions.hooks import PipelineHook
from app.extensions.speaker_detector import SpeakerDetectorHook

__all__ = ["AudioDuckerHook", "AudioPitchHook", "PipelineHook", "SpeakerDetectorHook"]
