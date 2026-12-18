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

        # Load additional 22.05 kHz medium German voices for mission characters (no low models)
        extra_models = {
            "emotional": MODELS_DIR / "de_DE-thorsten_emotional-medium.onnx",
            "mls": MODELS_DIR / "de_DE-mls-medium.onnx",
        }
        for key, path in extra_models.items():
            if path.exists():
                self._voices[key] = PiperVoice.load(str(path))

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

        # Fixed Lucia / female default -> kerstin-medium
        if any(k in low for k in ("katja", "kerstin", "lucia", "female")):
            return self._voices.get("lucia", self._voices["jason"]), self.config.piper_speaker_id

        # Additional female voices (distinct 22.05 kHz medium speakers from mls)
        if "amala" in low and "mls" in self._voices:
            return self._voices["mls"], 5    # ~179 Hz female
        if "tanja" in low and "mls" in self._voices:
            return self._voices["mls"], 10   # ~232 Hz female
        if "ingrid" in low and "mls" in self._voices:
            return self._voices["mls"], 12   # ~216 Hz female
        if "leni" in low and "mls" in self._voices:
            return self._voices["mls"], 19   # ~200 Hz female

        # Additional male voices (distinct 22.05 kHz medium speakers from mls — NOT Thorsten!)
        if "killian" in low and "mls" in self._voices:
            return self._voices["mls"], 7    # ~87 Hz deep male (e.g. Dre'Quan)
        if "christoph" in low and "mls" in self._voices:
            return self._voices["mls"], 3    # ~129 Hz mid-high male
        if "jonas" in low and "mls" in self._voices:
            return self._voices["mls"], 1    # ~106 Hz mid male
        if "jan" in low and "mls" in self._voices:
            return self._voices["mls"], 6    # ~93 Hz deep male

        # Fixed Jason / male default -> thorsten-high
        return self._voices["jason"], self.config.piper_speaker_id

    def synthesize(self, text: str, voice_override: str | None = None) -> SynthesizedAudio:
        spoken = _prepare_german_tts_text(text)
        length_scale = self.config.piper_length_scale
        if len(spoken) > 75:
            length_scale = min(length_scale, 0.84)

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
