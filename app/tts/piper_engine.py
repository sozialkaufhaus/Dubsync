"""Local offline TTS engine powered by piper-tts with 6 German voices in RAM."""

from __future__ import annotations

import io
import logging
import re
import wave
from pathlib import Path

from app.config import MODELS_DIR, TTSConfig
from app.tts.base import BaseTTS, SynthesizedAudio

logger = logging.getLogger(__name__)

_DOLLAR_RE = re.compile(r"\$(\d+)")


def _prepare_german_tts_text(text: str) -> str:
    """Normalize symbols so Piper pronounces game subtitles clearly."""
    cleaned = text.replace("...", ", ").replace("…", ", ")
    cleaned = _DOLLAR_RE.sub(r"\1 Dollar", cleaned)
    cleaned = cleaned.replace("%", " Prozent").replace("€", " Euro")
    return cleaned.strip()


class PiperTTSEngine(BaseTTS):
    """Clear, offline German TTS keeping up to 6 Piper ONNX models warm in RAM."""

    def __init__(self, config: TTSConfig) -> None:
        super().__init__(config)
        try:
            from piper_tts import PiperVoice
            from piper_tts.config import SynthesisConfig
        except ImportError:
            from piper import PiperVoice
            from piper.config import SynthesisConfig

        self._SynthesisConfig = SynthesisConfig
        self._voices: dict[str, object] = {}

        # Load primary male (Jason) and female (Lucia) medium models
        male_path = Path(config.piper_model_path)
        if not male_path.exists():
            raise FileNotFoundError(f"Piper model not found: {male_path}")
        self._voices["jason"] = PiperVoice.load(str(male_path))

        female_path = Path(config.piper_female_model_path)
        if female_path.exists():
            self._voices["lucia"] = PiperVoice.load(str(female_path))

        # Auto-discover additional clean local .onnx models in models/ (excluding mumbled mls)
        known_files = {male_path.resolve(), female_path.resolve()} if female_path.exists() else {male_path.resolve()}
        if MODELS_DIR.exists():
            for onnx_path in sorted(MODELS_DIR.glob("*.onnx")):
                if onnx_path.resolve() in known_files or "mls" in onnx_path.stem.lower():
                    continue
                self._voices[onnx_path.stem] = PiperVoice.load(str(onnx_path))

        logger.info("Loaded %d local Piper voices in RAM: %s", len(self._voices), list(self._voices))

        # Warm up primary voices so first live subtitle has minimal latency
        for key in ("jason", "lucia"):
            if key in self._voices:
                self._warmup(self._voices[key])

    def _warmup(self, voice: object) -> None:
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(
                    "Hallo",
                    wf,
                    syn_config=self._SynthesisConfig(length_scale=self.config.piper_length_scale),
                )
        except Exception:
            pass

    def _resolve_voice_and_speaker(self, voice_override: str | None) -> tuple[object, int | None]:
        low = (voice_override or "").lower()

        # Fixed Lucia / female -> kerstin-medium (or any extra local female model if added)
        if any(k in low for k in ("katja", "kerstin", "lucia", "amala", "tanja", "ingrid", "leni", "seraphina", "female")):
            return self._voices.get("lucia", self._voices["jason"]), self.config.piper_speaker_id

        # Offline clean male fallbacks if extra models exist in models/
        emotional = self._voices.get("de_DE-thorsten_emotional-medium")
        thorsten_med = self._voices.get("de_DE-thorsten-medium")
        if "killian" in low and emotional is not None:
            return emotional, 4  # 'neutral' style
        if "christoph" in low and thorsten_med is not None:
            return thorsten_med, None
        if "jonas" in low and emotional is not None:
            return emotional, 0  # 'amused' style
        if ("jan" in low or "florian" in low) and emotional is not None:
            return emotional, 1  # 'angry' style

        # Fixed Jason / male default -> thorsten-high
        return self._voices["jason"], self.config.piper_speaker_id

    def synthesize(
        self,
        text: str,
        voice_override: str | None = None,
        speed_boost: float = 1.0,
    ) -> SynthesizedAudio:
        spoken = _prepare_german_tts_text(text)
        length_scale = self.config.piper_length_scale / max(0.8, speed_boost)
        if len(spoken) > 75:
            length_scale = min(length_scale, 0.84)
        length_scale = max(0.72, length_scale)

        voice, speaker_id = self._resolve_voice_and_speaker(voice_override)
        syn_cfg = self._SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=0.55,
            noise_w_scale=0.70,
        )
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(spoken, wav_file, syn_config=syn_cfg)
        return SynthesizedAudio(data=buffer.getvalue(), audio_format="wav")
