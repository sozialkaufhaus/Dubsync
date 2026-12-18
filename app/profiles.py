"""Built-in profiles for different games and capture setups."""

from __future__ import annotations

from dataclasses import dataclass

import mss

from app.config import AppConfig, ScreenROI


@dataclass(frozen=True)
class RelativeROI:
    """Screen region expressed as fractions (0.0..1.0) of monitor width/height."""

    x_start: float
    y_start: float
    x_end: float
    y_end: float

    def to_screen_roi(self, monitor_index: int = 1) -> ScreenROI:
        with mss.mss() as sct:
            monitors = sct.monitors
            mon = monitors[monitor_index] if monitor_index < len(monitors) else monitors[1]
            w = mon["width"]
            h = mon["height"]
            left = mon["left"] + int(w * self.x_start)
            top = mon["top"] + int(h * self.y_start)
            width = max(50, int(w * (self.x_end - self.x_start)))
            height = max(30, int(h * (self.y_end - self.y_start)))
            return ScreenROI(left=left, top=top, width=width, height=height, monitor=monitor_index)


@dataclass(frozen=True)
class DubsyncProfile:
    """Named preset configuring ROI, OCR, deduplication, and TTS parameters."""

    key: str
    display_name: str
    description: str
    relative_roi: RelativeROI | None
    fps: float
    upscale_factor: float
    min_confidence: float
    similarity_threshold: float
    edge_rate: str
    speaker_detection: bool
    strip_speaker_name: bool


PROFILES: dict[str, DubsyncProfile] = {
    "gta-remote-play": DubsyncProfile(
        key="gta-remote-play",
        display_name="GTA – Xbox Remote Play",
        description="Optimiert für GTA-Untertitel über der Xbox Remote Play Leiste (inkl. 21:9/16:9).",
        # Verified against live play.xbox.com stream: box sits at y=82.5%..89.8%, x=22%..78%
        relative_roi=RelativeROI(x_start=0.22, y_start=0.80, x_end=0.78, y_end=0.91),
        fps=5.0,
        upscale_factor=1.0,
        min_confidence=0.60,
        similarity_threshold=76.0,
        edge_rate="+18%",
        speaker_detection=True,
        strip_speaker_name=True,
    ),
    "standard": DubsyncProfile(
        key="standard",
        display_name="Standard (Unterer Bereich)",
        description="Allgemeines Profil für Spiele-Untertitel im unteren Bildschirmbereich.",
        relative_roi=RelativeROI(x_start=0.15, y_start=0.75, x_end=0.85, y_end=0.95),
        fps=5.0,
        upscale_factor=1.3,
        min_confidence=0.45,
        similarity_threshold=82.0,
        edge_rate="+18%",
        speaker_detection=True,
        strip_speaker_name=True,
    ),
    "custom": DubsyncProfile(
        key="custom",
        display_name="Eigener Bereich (Manuell)",
        description="Verwendet den manuell per Maus gewählten Bereich (roi_config.json).",
        relative_roi=None,
        fps=2.5,
        upscale_factor=1.5,
        min_confidence=0.45,
        similarity_threshold=82.0,
        edge_rate="+10%",
        speaker_detection=True,
        strip_speaker_name=True,
    ),
}


def apply_profile(config: AppConfig, profile_key: str) -> DubsyncProfile:
    """Apply a named profile to an AppConfig instance."""
    profile = PROFILES.get(profile_key)
    if profile is None:
        raise ValueError(f"Unknown profile '{profile_key}'. Available: {list(PROFILES)}")

    config.fps = profile.fps
    config.ocr.upscale_factor = profile.upscale_factor
    config.ocr.min_confidence = profile.min_confidence
    config.dedup.similarity_threshold = profile.similarity_threshold
    config.tts.edge_rate = profile.edge_rate
    config.speaker_detection = profile.speaker_detection
    config.strip_speaker_name = profile.strip_speaker_name
    if profile.key == "gta-remote-play":
        config.tts.max_queue_size = 6
        config.tts.drop_oldest_on_full = False

    if profile.relative_roi is not None:
        config.roi = profile.relative_roi.to_screen_roi(config.roi.monitor)

    return profile
