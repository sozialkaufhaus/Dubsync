"""Thread-safe TTS queue player with parallel pre-synthesis and adaptive catch-up speed."""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from app.config import TTSConfig
from app.extensions.hooks import NoOpHook, PipelineHook, SpeechMetadata
from app.tts.base import BaseTTS, SynthesizedAudio

logger = logging.getLogger(__name__)


class TTSQueuePlayer:
    """Pre-synthesizes upcoming subtitles in parallel so dialogues play back-to-back without gaps."""

    def __init__(
        self,
        engine: BaseTTS,
        config: TTSConfig,
        hooks: list[PipelineHook] | None = None,
    ) -> None:
        self._engine = engine
        self._config = config
        self._hooks: list[PipelineHook] = hooks if hooks is not None else [NoOpHook()]
        self._queue: queue.Queue[tuple[SpeechMetadata, Future[tuple[SynthesizedAudio, float]]] | None] = (
            queue.Queue(maxsize=max(1, config.max_queue_size))
        )
        self._synth_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-presynth")
        self._stop_event = threading.Event()
        self._interrupt_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._mixer_ready = False

    def start(self) -> None:
        """Pre-warm mixer and start the background audio worker thread."""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._interrupt_event.clear()
        try:
            self._init_mixer()
        except Exception as exc:
            logger.debug("Mixer pre-warm skipped: %s", exc)
        self._worker = threading.Thread(target=self._run, name="tts-queue-worker", daemon=True)
        self._worker.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the worker to stop and wait for it to exit."""
        self._stop_event.set()
        self._interrupt_event.set()
        self._clear_queue()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout=timeout)
            self._worker = None
        self._synth_pool.shutdown(wait=False, cancel_futures=True)
        self._shutdown_mixer()

    def _synthesize_with_timing(
        self,
        meta: SpeechMetadata,
        speed_boost: float,
    ) -> tuple[SynthesizedAudio, float]:
        t0 = time.perf_counter()
        try:
            audio = self._engine.synthesize(
                meta.text,
                voice_override=meta.voice_override,
                speed_boost=speed_boost,
            )
        except TypeError:
            audio = self._engine.synthesize(meta.text, voice_override=meta.voice_override)
        return audio, (time.perf_counter() - t0) * 1000.0

    def enqueue(self, meta: SpeechMetadata, interrupt: bool = True) -> None:
        """Start synthesizing immediately in background and queue for gapless playback."""
        if self._stop_event.is_set():
            return

        if interrupt and self._config.interrupt_on_new:
            self._clear_queue()
            self._interrupt_event.set()

        backlog = self._queue.qsize()
        # Adaptive catch-up speed when multiple dialogue lines are queued
        speed_boost = 1.0 + min(0.30, backlog * 0.10)

        if self._queue.full() and self._config.drop_oldest_on_full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass

        future = self._synth_pool.submit(self._synthesize_with_timing, meta, speed_boost)
        try:
            self._queue.put_nowait((meta, future))
        except queue.Full:
            future.cancel()
            logger.debug("TTS queue full; skipped subtitle: %s", meta.text)

    def _clear_queue(self) -> None:
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
                if item is not None:
                    item[1].cancel()
            except queue.Empty:
                break

    def _init_mixer(self) -> None:
        if self._mixer_ready:
            return
        import pygame

        pygame.mixer.init()
        self._mixer_ready = True

    def _shutdown_mixer(self) -> None:
        if not self._mixer_ready:
            return
        try:
            import pygame

            pygame.mixer.music.stop()
            pygame.mixer.quit()
        except Exception:
            pass
        self._mixer_ready = False

    def _play_audio(self, audio: SynthesizedAudio) -> None:
        if not audio.data:
            return
        self._init_mixer()
        import pygame

        stream = io.BytesIO(audio.data)
        pygame.mixer.music.load(stream, namehint=audio.audio_format)
        pygame.mixer.music.play()
        while (
            pygame.mixer.music.get_busy()
            and not self._stop_event.is_set()
            and not self._interrupt_event.is_set()
        ):
            time.sleep(0.015)
        if self._stop_event.is_set() or self._interrupt_event.is_set():
            pygame.mixer.music.stop()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                entry = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if entry is None:
                break

            item, future = entry
            self._interrupt_event.clear()
            try:
                audio, synth_ms = future.result()

                if self._interrupt_event.is_set() or self._stop_event.is_set():
                    continue

                if item.frame_ts > 0:
                    tts_start_ms = (time.perf_counter() - item.frame_ts) * 1000.0
                    logger.info(
                        "Latenz -> OCR: %.0f ms | TTS-Synth: %.0f ms | TTS-Start: %.0f ms [%s]",
                        item.ocr_ms,
                        synth_ms,
                        tts_start_ms,
                        item.speaker_id or "Standard",
                    )

                for hook in self._hooks:
                    hook.on_speech_start(item)
                try:
                    self._play_audio(audio)
                finally:
                    for hook in self._hooks:
                        hook.on_speech_end(item)
            except Exception as exc:
                logger.exception("TTS playback failed for %r: %s", item.text, exc)
            finally:
                self._queue.task_done()
