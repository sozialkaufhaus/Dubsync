"""Automatic Windows per-app audio ducking using pycaw (ISimpleAudioVolume)."""

from __future__ import annotations

import logging
import os

from app.extensions.hooks import NoOpHook, SpeechMetadata

logger = logging.getLogger(__name__)


class AudioDuckerHook(NoOpHook):
    """Lowers game/browser audio volume while TTS is speaking and restores it afterwards."""

    def __init__(self, duck_level: float = 0.25, enabled: bool = True) -> None:
        self.duck_level = max(0.0, min(1.0, float(duck_level)))
        self.enabled = enabled
        self._own_pid = os.getpid()
        self._saved_volumes: dict[int, tuple[object, float]] = {}

    def _get_sessions(self) -> list[object]:
        from pycaw.pycaw import AudioUtilities

        return list(AudioUtilities.GetAllSessions())

    def on_speech_start(self, meta: SpeechMetadata) -> None:
        if not self.enabled:
            return
        try:
            import comtypes
            from pycaw.pycaw import ISimpleAudioVolume

            comtypes.CoInitialize()
            self._saved_volumes.clear()
            for session in self._get_sessions():
                proc = getattr(session, "Process", None)
                if proc is None or proc.pid == self._own_pid:
                    continue
                ctl = getattr(session, "_ctl", None)
                if ctl is None:
                    continue
                vol = ctl.QueryInterface(ISimpleAudioVolume)
                current = float(vol.GetMasterVolume())
                if current > self.duck_level:
                    self._saved_volumes[proc.pid] = (vol, current)
                    vol.SetMasterVolume(self.duck_level, None)
        except Exception as exc:
            logger.debug("Audio ducking start skipped: %s", exc)

    def on_speech_end(self, meta: SpeechMetadata) -> None:
        if not self._saved_volumes:
            return
        try:
            for _pid, (vol, original) in list(self._saved_volumes.items()):
                try:
                    vol.SetMasterVolume(original, None)
                except Exception:
                    pass
        finally:
            self._saved_volumes.clear()
