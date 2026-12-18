"""Core subtitle processing pipeline: Pixel-Diff -> OCR -> Deduplication -> Hooks -> TTS."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.config import AppConfig
from app.dedup import SubtitleDeduplicator
from app.extensions import AudioDuckerHook, AudioPitchHook, PipelineHook, SpeakerDetectorHook
from app.extensions.hooks import NoOpHook, SpeechMetadata
from app.extensions.speaker_detector import has_speaker_prefix
from app.ocr import BaseOCR, create_ocr_engine
from app.tts import BaseTTS, TTSQueuePlayer, create_tts_engine

logger = logging.getLogger(__name__)


@dataclass
class FrameProcessResult:
    """Result returned after processing a single subtitle frame."""

    raw_text: str
    spoken_text: str | None
    confidence: float
    ocr_ms: float = 0.0
    skipped_diff: bool = False


class SubtitlePipeline:
    """Coordinates fast pixel-diff, OCR, deduplication, hooks, and interruptible TTS playback."""

    def __init__(
        self,
        config: AppConfig,
        ocr_engine: BaseOCR | None = None,
        tts_engine: BaseTTS | None = None,
        hooks: list[PipelineHook] | None = None,
    ) -> None:
        self.config = config
        self.ocr = ocr_engine or create_ocr_engine(config.ocr)
        self.dedup = SubtitleDeduplicator(config.dedup)
        if hooks is not None:
            self.hooks = hooks
        else:
            built_hooks: list[PipelineHook] = []
            if config.speaker_detection:
                built_hooks.append(SpeakerDetectorHook(strip_prefix=config.strip_speaker_name))
            if config.pitch_detection:
                built_hooks.append(AudioPitchHook())
            if config.audio_ducking:
                built_hooks.append(AudioDuckerHook(duck_level=config.duck_level))
            self.hooks = built_hooks if built_hooks else [NoOpHook()]
        self.tts_engine = tts_engine or create_tts_engine(config.tts)
        self.player = TTSQueuePlayer(self.tts_engine, config.tts, hooks=self.hooks)
        self._lock = threading.Lock()
        self._prev_diff_thumb: np.ndarray | None = None
        self.last_spoken_text: str = ""

    def start(self) -> None:
        """Start background TTS playback worker and any stateful hooks."""
        for hook in self.hooks:
            if hasattr(hook, "start"):
                hook.start()
        self.player.start()

    def stop(self) -> None:
        """Stop background TTS playback worker and stateful hooks."""
        self.player.stop()
        for hook in self.hooks:
            if hasattr(hook, "stop"):
                hook.stop()

    def _has_frame_changed(self, image: np.ndarray) -> bool:
        """Fast <0.5ms pixel-diff check on downscaled grayscale ROI to skip static frames."""
        if self.config.pixel_diff_threshold <= 0:
            return True
        if image is None or image.size == 0:
            return False

        if len(image.shape) == 3 and image.shape[2] >= 3:
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        thumb = cv2.resize(gray, (160, 48), interpolation=cv2.INTER_AREA)

        if self._prev_diff_thumb is None or self._prev_diff_thumb.shape != thumb.shape:
            self._prev_diff_thumb = thumb
            return True

        mean_diff = float(np.mean(cv2.absdiff(self._prev_diff_thumb, thumb)))
        if mean_diff < self.config.pixel_diff_threshold:
            return False

        self._prev_diff_thumb = thumb
        return True

    def process_frame(self, image: np.ndarray) -> FrameProcessResult:
        """Run pixel-diff + OCR + deduplication per line and enqueue new speech."""
        frame_ts = time.perf_counter()

        if not self._has_frame_changed(image):
            return FrameProcessResult(raw_text="", spoken_text=None, confidence=0.0, skipped_diff=True)

        t_ocr0 = time.perf_counter()
        ocr_result = self.ocr.extract_text(image)
        ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0

        if not ocr_result.text and not ocr_result.lines:
            return FrameProcessResult(
                raw_text="", spoken_text=None, confidence=ocr_result.confidence, ocr_ms=ocr_ms
            )

        raw_lines = ocr_result.lines if ocr_result.lines else [ocr_result.text]
        # Merge wrapped continuation lines (no new 'Speaker:' prefix) with the previous line
        lines: list[str] = []
        for raw_line in raw_lines:
            if lines and not has_speaker_prefix(raw_line):
                lines[-1] = f"{lines[-1]} {raw_line}".strip()
            else:
                lines.append(raw_line)

        spoken_parts: list[str] = []

        for idx, line in enumerate(lines):
            with self._lock:
                to_speak = self.dedup.should_speak(line)
            if not to_speak:
                continue

            meta = SpeechMetadata(text=to_speak, frame_ts=frame_ts, ocr_ms=ocr_ms)
            speaker_hook = next((h for h in self.hooks if isinstance(h, SpeakerDetectorHook)), None)
            for hook in self.hooks:
                if hasattr(hook, "enrich_metadata"):
                    meta = hook.enrich_metadata(meta, speaker_hook=speaker_hook)
                else:
                    detected = hook.on_text_detected(meta.text)
                    if detected.voice_override is not None or meta.voice_override is None:
                        meta = detected
                meta.frame_ts = frame_ts
                meta.ocr_ms = ocr_ms
            # Final fallback if pitch was disabled or silent for an unknown named speaker
            if meta.voice_override is None and meta.speaker_id and speaker_hook is not None:
                meta.voice_override = speaker_hook.get_voice_for_speaker(meta.speaker_id)

            self.last_spoken_text = meta.text
            spoken_parts.append(meta.text)
            logger.info(
                "OCR: %.0f ms | Subtitle [%s]: %s (conf=%.2f)",
                ocr_ms,
                meta.speaker_id or "Standard",
                meta.text,
                ocr_result.confidence,
            )
            # Only the first new line in a frame interrupts ongoing audio;
            # a second simultaneous speaker line queues cleanly behind it.
            self.player.enqueue(meta, interrupt=(idx == 0))

        return FrameProcessResult(
            raw_text=ocr_result.text,
            spoken_text=" | ".join(spoken_parts) if spoken_parts else None,
            confidence=ocr_result.confidence,
            ocr_ms=ocr_ms,
        )
