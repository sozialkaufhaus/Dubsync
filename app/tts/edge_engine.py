"""Online neural TTS fallback using edge-tts with persistent event loop and dynamic rate."""

from __future__ import annotations

import asyncio
import logging
import threading

import edge_tts

from app.config import TTSConfig
from app.tts.base import BaseTTS, SynthesizedAudio

logger = logging.getLogger(__name__)


class EdgeTTSEngine(BaseTTS):
    """Natural German TTS via Microsoft Edge's online neural voices."""

    def __init__(self, config: TTSConfig) -> None:
        super().__init__(config)
        self._loop = asyncio.new_event_loop()
        self._loop_lock = threading.Lock()
        logger.info("Initialized Edge TTS (voice=%s, rate=%s).", config.edge_voice, config.edge_rate)

    def _effective_rate(self, text: str, speed_boost: float = 1.0) -> str:
        base = 18
        if self.config.edge_rate.startswith("+") and self.config.edge_rate.endswith("%"):
            try:
                base = int(self.config.edge_rate[1:-1])
            except ValueError:
                pass
        if len(text) > 65:
            base = max(base, 26)
        if speed_boost > 1.05:
            base = min(45, int(base + (speed_boost - 1.0) * 60))
        return f"+{base}%"

    async def _synthesize_async(self, text: str, voice: str, rate: str) -> bytes:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    def synthesize(
        self,
        text: str,
        voice_override: str | None = None,
        speed_boost: float = 1.0,
    ) -> SynthesizedAudio:
        voice = voice_override or self.config.edge_voice
        rate = self._effective_rate(text, speed_boost=speed_boost)
        with self._loop_lock:
            audio_bytes = self._loop.run_until_complete(self._synthesize_async(text, voice, rate))
        return SynthesizedAudio(data=audio_bytes, audio_format="mp3")
