"""Speaker detection hook for GTA-style 'Name: Text' subtitles with multi-voice mapping."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from app.config import BASE_DIR
from app.extensions.hooks import NoOpHook, SpeechMetadata

logger = logging.getLogger(__name__)

SPEAKER_VOICES_PATH = BASE_DIR / "speaker_voices.json"

# Fixed voices for GTA VI characters (gta.fandom.com/wiki/Characters_in_GTA_VI)
PINNED_SPEAKER_VOICES: dict[str, str] = {
    # Protagonists (local Piper high/medium in Hybrid mode)
    "jason": "de-DE-ConradNeural",
    "jason duval": "de-DE-ConradNeural",
    "lucia": "de-DE-KatjaNeural",
    "lucia caminos": "de-DE-KatjaNeural",
    # Male supporting characters (distinct Edge-HD studio voices + clean local fallbacks)
    "dre'quan": "de-DE-KillianNeural",
    "dre'quan priest": "de-DE-KillianNeural",
    "dre'ouan": "de-DE-KillianNeural",
    "dre": "de-DE-KillianNeural",
    "brian": "de-DE-ChristophNeural",
    "brian heder": "de-DE-ChristophNeural",
    "cal": "de-AT-JonasNeural",
    "cal hampton": "de-AT-JonasNeural",
    "boobie": "de-CH-JanNeural",
    "boobie ike": "de-CH-JanNeural",
    "mr. ike": "de-CH-JanNeural",
    "raul": "de-DE-FlorianMultilingualNeural",
    "raul bautista": "de-DE-FlorianMultilingualNeural",
    # Female supporting characters (Real Dimez & others)
    "bae-luxe": "de-DE-AmalaNeural",
    "bae-lux": "de-DE-AmalaNeural",
    "bae": "de-DE-AmalaNeural",
    "roxy": "de-DE-TanjaNeural",
    "cash city gana": "de-AT-IngridNeural",
}

# Verified voice pools for dynamically encountered characters
MALE_VOICES: list[str] = [
    "de-DE-KillianNeural",
    "de-DE-ChristophNeural",
    "de-AT-JonasNeural",
    "de-CH-JanNeural",
    "de-DE-FlorianMultilingualNeural",
    "de-DE-ConradNeural",
]

FEMALE_VOICES: list[str] = [
    "de-DE-AmalaNeural",
    "de-DE-TanjaNeural",
    "de-AT-IngridNeural",
    "de-CH-LeniNeural",
    "de-DE-SeraphinaMultilingualNeural",
    "de-DE-KatjaNeural",
]

# Matches "Lucia: Text", "Dre'Quan: Text", "[Jason]: Text", "Polizist 1: Text"
_SPEAKER_RE = re.compile(
    r"^\s*\[?([A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß0-9 _.'’\-]{1,28})\]?\s*:\s*(.+)$",
    re.DOTALL,
)


def has_speaker_prefix(text: str) -> bool:
    """Return True if the line begins with a 'Speaker: ...' prefix."""
    return bool(_SPEAKER_RE.match(text))

_FEMALE_HINT_NAMES = {
    "lucia", "maria", "anna", "lisa", "sarah", "laura", "julia", "lena", "emma",
    "sophie", "sofia", "mia", "hannah", "claire", "kate", "jessica", "amanda",
    "tracy", "molly", "paige", "agatha", "sessanta", "imani", "frau", "dame",
    "mutter", "mama", "oma", "schwester", "freundin", "polizistin", "ärztin",
}

_MALE_EXCEPTION_NAMES = {
    "joshua", "luca", "nikola", "andrea", "sascha", "mischa", "elias", "lukas",
    "mike", "dave", "pete", "steve", "joe", "charlie", "jesse", "brucie",
}


def _looks_female(name_lower: str) -> bool:
    # Normalize common OCR lookalikes in character names (e.g. Luc1a -> lucia, Lucla -> lucia)
    normalized = (
        name_lower.replace("1", "i")
        .replace("|", "l")
        .replace("0", "o")
        .replace("ú", "u")
        .replace("á", "a")
    )
    first_word = normalized.split()[0]
    if first_word in _MALE_EXCEPTION_NAMES:
        return False
    if first_word in _FEMALE_HINT_NAMES or first_word == "lucla" or any(
        hint in normalized for hint in ("frau ", "polizistin", "dame")
    ):
        return True
    if first_word.endswith(("a", "ia", "ina", "ine", "elle", "ette", "in")):
        return True
    return False


class SpeakerDetectorHook(NoOpHook):
    """Detects 'Speaker: Text' prefixes and assigns a consistent German voice per speaker."""

    def __init__(
        self,
        strip_prefix: bool = True,
        registry_path: Path | None = SPEAKER_VOICES_PATH,
    ) -> None:
        self.strip_prefix = strip_prefix
        self._registry_path = registry_path
        self._speaker_voices: dict[str, str] = dict(PINNED_SPEAKER_VOICES)
        self._male_idx = 0
        self._female_idx = 0
        self._load_registry()

    def _load_registry(self) -> None:
        if self._registry_path is None or not self._registry_path.exists():
            return
        try:
            saved = json.loads(self._registry_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k not in PINNED_SPEAKER_VOICES and isinstance(v, str):
                        self._speaker_voices[k] = v
        except Exception:
            pass

    def _save_registry(self) -> None:
        if self._registry_path is None:
            return
        try:
            self._registry_path.write_text(
                json.dumps(self._speaker_voices, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_voice_for_speaker(self, speaker: str, gender_hint: str | None = None) -> str:
        key = speaker.strip().lower()
        # Normalize OCR variants of Lucia/Jason to their pinned keys
        norm_key = key.replace("1", "i").replace("|", "l").replace("0", "o")
        if norm_key in ("lucia", "lucla"):
            key = "lucia"
        elif norm_key == "jason":
            key = "jason"

        if key in self._speaker_voices:
            return self._speaker_voices[key]

        is_female = (gender_hint == "female") if gender_hint in ("male", "female") else _looks_female(key)
        if is_female:
            voice = FEMALE_VOICES[self._female_idx % len(FEMALE_VOICES)]
            self._female_idx += 1
        else:
            voice = MALE_VOICES[self._male_idx % len(MALE_VOICES)]
            self._male_idx += 1

        self._speaker_voices[key] = voice
        self._save_registry()
        logger.info("Assigned voice %s to speaker '%s' (gender=%s)", voice, speaker, gender_hint or "name-heuristic")
        return voice

    def is_known_speaker(self, speaker: str) -> bool:
        key = speaker.strip().lower()
        norm_key = key.replace("1", "i").replace("|", "l").replace("0", "o")
        if norm_key in ("lucia", "lucla", "jason"):
            return True
        return key in self._speaker_voices

    def on_text_detected(self, text: str) -> SpeechMetadata:
        match = _SPEAKER_RE.match(text)
        if not match:
            return SpeechMetadata(text=text)

        speaker = match.group(1).strip()
        utterance = match.group(2).strip()
        if not utterance:
            return SpeechMetadata(text=text)

        spoken_text = utterance if self.strip_prefix else text
        # If speaker is pinned (Lucia/Jason) or already known, assign immediately;
        # otherwise let AudioPitchHook determine gender from the real game voice first.
        if self.is_known_speaker(speaker):
            voice = self.get_voice_for_speaker(speaker)
            return SpeechMetadata(text=spoken_text, speaker_id=speaker, voice_override=voice)

        return SpeechMetadata(text=spoken_text, speaker_id=speaker, voice_override=None)
