"""Real-time game audio pitch (F0) & gender detection via Windows WASAPI loopback."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

from app.extensions.hooks import NoOpHook, SpeechMetadata

logger = logging.getLogger(__name__)

DEFAULT_MALE_VOICE = "de-DE-ConradNeural"
DEFAULT_FEMALE_VOICE = "de-DE-KatjaNeural"


def estimate_pitch_hz(
    samples: np.ndarray,
    sample_rate: int,
    fmin: float = 75.0,
    fmax: float = 280.0,
    rms_threshold: float = 0.008,
) -> float | None:
    """Estimate median fundamental frequency F0 (Hz) across voiced frames using numpy autocorrelation."""
    if samples.size == 0 or sample_rate <= 0:
        return None

    # Downsample to <= 16 kHz for fast (<2 ms) autocorrelation
    step = max(1, sample_rate // 16000)
    if step > 1:
        samples = samples[::step]
        sample_rate = sample_rate // step

    frame_len = max(256, int(sample_rate * 0.04))  # 40 ms frames
    hop_len = max(128, frame_len // 2)
    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(frame_len - 1, int(sample_rate / fmin))
    if max_lag <= min_lag:
        return None

    pitches: list[float] = []
    for start in range(0, len(samples) - frame_len + 1, hop_len):
        frame = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < rms_threshold:
            continue

        frame = frame - np.mean(frame)
        energy = float(np.dot(frame, frame))
        if energy <= 1e-9:
            continue

        # Normalized autocorrelation via FFT for O(N log N) speed
        n_fft = 1 << (2 * frame_len - 1).bit_length()
        spec = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_len]
        acf = acf / energy

        segment = acf[min_lag : max_lag + 1]
        if segment.size == 0:
            continue
        best_idx = int(np.argmax(segment))
        peak_val = float(segment[best_idx])
        if peak_val >= 0.35:
            lag = min_lag + best_idx
            pitches.append(sample_rate / lag)

    if not pitches:
        return None
    return float(np.median(pitches))


def classify_gender_from_pitch(pitch_hz: float | None) -> str | None:
    """Classify speaker gender from F0 in Hz ('male' ~80-160 Hz, 'female' ~165-280 Hz)."""
    if pitch_hz is None:
        return None
    if 75.0 <= pitch_hz <= 160.0:
        return "male"
    if 165.0 <= pitch_hz <= 285.0:
        return "female"
    return None


class AudioPitchHook(NoOpHook):
    """Listens to Windows WASAPI loopback audio and infers speaker gender when no name is shown."""

    def __init__(self, buffer_seconds: float = 0.5) -> None:
        self._buffer_seconds = buffer_seconds
        self._sample_rate = 48000
        self._buffer: deque[np.ndarray] = deque()
        self._buffer_samples = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._tts_speaking = False
        self._mute_until = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start background WASAPI loopback capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_capture, name="wasapi-pitch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background WASAPI loopback capture thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def on_speech_start(self, meta: SpeechMetadata) -> None:
        self._tts_speaking = True

    def on_speech_end(self, meta: SpeechMetadata) -> None:
        self._tts_speaking = False
        self._mute_until = time.monotonic() + 0.15

    def _append_samples(self, mono: np.ndarray) -> None:
        max_samples = int(self._sample_rate * self._buffer_seconds)
        with self._lock:
            self._buffer.append(mono)
            self._buffer_samples += mono.size
            while self._buffer_samples > max_samples and self._buffer:
                dropped = self._buffer.popleft()
                self._buffer_samples -= dropped.size

    def get_recent_pitch_and_gender(self) -> tuple[float | None, str | None]:
        with self._lock:
            if not self._buffer:
                return None, None
            audio = np.concatenate(list(self._buffer))
            sr = self._sample_rate
        pitch = estimate_pitch_hz(audio, sr)
        return pitch, classify_gender_from_pitch(pitch)

    def enrich_metadata(self, meta: SpeechMetadata, speaker_hook: object | None = None) -> SpeechMetadata:
        """Set voice_override from game audio pitch if not already set."""
        if meta.voice_override is not None:
            return meta
        pitch, gender = self.get_recent_pitch_and_gender()

        # If a named speaker (e.g. 'Bae-Lux') is waiting for gender, assign & persist via SpeakerDetectorHook
        if meta.speaker_id and speaker_hook is not None and hasattr(speaker_hook, "get_voice_for_speaker"):
            meta.voice_override = speaker_hook.get_voice_for_speaker(meta.speaker_id, gender_hint=gender)
            return meta

        if gender == "female":
            meta.voice_override = DEFAULT_FEMALE_VOICE
            meta.speaker_id = meta.speaker_id or f"Pitch-F({pitch:.0f}Hz)"
        elif gender == "male":
            meta.voice_override = DEFAULT_MALE_VOICE
            meta.speaker_id = meta.speaker_id or f"Pitch-M({pitch:.0f}Hz)"
        return meta

    def _run_capture(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            logger.warning("pyaudiowpatch not installed; game audio pitch detection disabled.")
            return

        p = pyaudio.PyAudio()
        stream = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            if not default_speakers.get("isLoopbackDevice", False):
                for loopback in p.get_loopback_device_info_generator():
                    if default_speakers["name"] in loopback["name"]:
                        default_speakers = loopback
                        break

            self._sample_rate = int(default_speakers["defaultSampleRate"])
            channels = int(default_speakers["maxInputChannels"])
            chunk = max(512, int(self._sample_rate * 0.04))

            stream = p.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=self._sample_rate,
                frames_per_buffer=chunk,
                input=True,
                input_device_index=default_speakers["index"],
            )
            logger.info(
                "WASAPI loopback pitch listener active on '%s' (%d Hz)",
                default_speakers["name"],
                self._sample_rate,
            )

            while not self._stop_event.is_set():
                raw = stream.read(chunk, exception_on_overflow=False)
                if self._tts_speaking or time.monotonic() < self._mute_until:
                    continue
                arr = np.frombuffer(raw, dtype=np.float32)
                if channels > 1:
                    arr = arr.reshape(-1, channels).mean(axis=1)
                self._append_samples(arr)
        except Exception as exc:
            logger.warning("WASAPI pitch capture unavailable (%s); continuing without pitch detection.", exc)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            p.terminate()
