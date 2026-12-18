"""Fuzzy subtitle deduplication to avoid re-reading static or flickering subtitles."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass

try:
    from rapidfuzz import fuzz

    def _similarity(a: str, b: str) -> float:
        return float(fuzz.ratio(a, b))
except ImportError:
    from difflib import SequenceMatcher

    def _similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100.0

from app.config import DedupConfig

_NON_ALNUM_RE = re.compile(r"[^\w\säöüÄÖÜß]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize subtitle text for comparison."""
    cleaned = _NON_ALNUM_RE.sub("", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


@dataclass
class _SpokenEntry:
    normalized: str
    timestamp: float


class SubtitleDeduplicator:
    """Filters out empty, noisy, or recently spoken subtitles."""

    def __init__(self, config: DedupConfig) -> None:
        self.config = config
        self._history: deque[_SpokenEntry] = deque(maxlen=max(1, config.history_size))
        self._candidate_norm: str = ""
        self._candidate_raw: str = ""
        self._candidate_count: int = 0

    def reset(self) -> None:
        """Clear spoken history and stability buffer."""
        self._history.clear()
        self._candidate_norm = ""
        self._candidate_raw = ""
        self._candidate_count = 0

    def should_speak(self, raw_text: str, now: float | None = None) -> str | None:
        """Return cleaned text if it should be spoken, or None to skip."""
        if not raw_text:
            self._reset_candidate()
            return None

        cleaned = _SPACE_RE.sub(" ", raw_text).strip()
        norm = normalize_text(cleaned)
        if len(norm) < self.config.min_chars:
            self._reset_candidate()
            return None

        # Optional stability check: require N consecutive similar frames
        if self.config.stability_frames > 1:
            if self._candidate_norm and _similarity(norm, self._candidate_norm) >= self.config.similarity_threshold:
                self._candidate_count += 1
                self._candidate_raw = cleaned
            else:
                self._candidate_norm = norm
                self._candidate_raw = cleaned
                self._candidate_count = 1

            if self._candidate_count < self.config.stability_frames:
                return None

        current_time = now if now is not None else time.monotonic()

        # Check against recent spoken subtitles within cooldown window
        for entry in reversed(self._history):
            if current_time - entry.timestamp > self.config.cooldown_seconds:
                continue
            score = _similarity(norm, entry.normalized)
            if score >= self.config.similarity_threshold:
                return None

        self._history.append(_SpokenEntry(normalized=norm, timestamp=current_time))
        self._reset_candidate()
        return cleaned

    def _reset_candidate(self) -> None:
        self._candidate_norm = ""
        self._candidate_raw = ""
        self._candidate_count = 0
