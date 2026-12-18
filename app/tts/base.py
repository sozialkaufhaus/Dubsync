"""Base TTS interface and engine factory."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from app.config import TTSConfig

logger = logging.getLogger(__name__)


@dataclass
class SynthesizedAudio:
    """In-memory audio buffer produced by a TTS engine."""

    data: bytes
    audio_format: str  # "wav" | "mp3"


class BaseTTS(ABC):
    """Abstract base class for TTS engines."""

    def __init__(self, config: TTSConfig) -> None:
        self.config = config

    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice_override: str | None = None,
        speed_boost: float = 1.0,
    ) -> SynthesizedAudio:
        """Convert German text into in-memory audio bytes."""


class HybridTTSEngine(BaseTTS):
    """Uses fast local Piper (thorsten-high / kerstin-medium) for Jason & Lucia,
    and crystal-clear Edge-TTS studio voices for all other distinct characters.
    """

    def __init__(self, piper: BaseTTS, edge: BaseTTS) -> None:
        self._piper = piper
        self._edge = edge

    def synthesize(
        self,
        text: str,
        voice_override: str | None = None,
        speed_boost: float = 1.0,
    ) -> SynthesizedAudio:
        low = (voice_override or "").lower()
        # Use local high/medium Piper for Jason (Conrad / default) and Lucia (Katja)
        if not voice_override or "conrad" in low or "katja" in low or "jason" in low or "lucia" in low:
            return self._piper.synthesize(text, voice_override=voice_override, speed_boost=speed_boost)
        try:
            return self._edge.synthesize(text, voice_override=voice_override, speed_boost=speed_boost)
        except Exception as exc:
            logger.debug("Edge-TTS failed for %r (%s); falling back to local Piper.", voice_override, exc)
            return self._piper.synthesize(text, voice_override=voice_override, speed_boost=speed_boost)


def create_tts_engine(config: TTSConfig) -> BaseTTS:
    """Create the configured TTS engine, supporting 'auto'/'hybrid' (Piper + Edge-HD)."""
    choice = config.engine.lower().strip()

    if choice in ("auto", "hybrid", "piper"):
        model_path = Path(config.piper_model_path)
        if model_path.exists():
            try:
                from app.tts.piper_engine import PiperTTSEngine

                piper = PiperTTSEngine(config)
                if choice in ("auto", "hybrid"):
                    try:
                        from app.tts.edge_engine import EdgeTTSEngine

                        return HybridTTSEngine(piper, EdgeTTSEngine(config))
                    except Exception as exc:
                        logger.warning("Edge-TTS unavailable (%s); using Piper only.", exc)
                return piper
            except Exception as exc:
                if choice == "piper":
                    raise
                logger.warning("Piper TTS unavailable (%s); falling back to Edge TTS.", exc)
        elif choice == "piper":
            raise FileNotFoundError(
                f"Piper voice model not found at {model_path}. "
                "Download a German .onnx + .onnx.json model or use --tts edge / --tts auto."
            )
        else:
            logger.info("No local Piper model at %s; using Edge TTS fallback.", model_path)

    if choice in ("auto", "hybrid", "edge"):
        from app.tts.edge_engine import EdgeTTSEngine

        return EdgeTTSEngine(config)

    raise ValueError(f"Unsupported TTS engine: {config.engine}")
