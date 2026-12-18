"""Hook interfaces for modularly extending Dubsync (e.g., Audio-Ducking, Speaker-Detection)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class SpeechMetadata:
    """Metadata passed to hooks before/after a subtitle is spoken."""

    text: str
    speaker_id: str | None = None
    voice_override: str | None = None
    frame_ts: float = 0.0
    ocr_ms: float = 0.0


class PipelineHook(Protocol):
    """Lifecycle hook for external extensions (Audio-Ducking, Speaker-Detection, logging)."""

    def on_text_detected(self, text: str) -> SpeechMetadata:
        """Transform or annotate detected subtitle text (e.g., extract speaker prefix)."""
        ...

    def on_speech_start(self, meta: SpeechMetadata) -> None:
        """Called immediately before TTS audio playback starts (e.g., duck game audio)."""
        ...

    def on_speech_end(self, meta: SpeechMetadata) -> None:
        """Called immediately after TTS audio playback finishes (e.g., restore game audio)."""
        ...


class NoOpHook:
    """Default no-op hook implementation."""

    def on_text_detected(self, text: str) -> SpeechMetadata:
        return SpeechMetadata(text=text)

    def on_speech_start(self, meta: SpeechMetadata) -> None:
        pass

    def on_speech_end(self, meta: SpeechMetadata) -> None:
        pass
