"""Central configuration for Dubsync."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
ROI_CONFIG_PATH = BASE_DIR / "roi_config.json"
MODELS_DIR = BASE_DIR / "models"


@dataclass
class ScreenROI:
    """Bounding box for screen capture in pixel coordinates."""

    left: int = 200
    top: int = 750
    width: int = 1520
    height: int = 250
    monitor: int = 1

    def to_mss_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }

    def save(self, path: Path = ROI_CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = ROI_CONFIG_PATH) -> ScreenROI | None:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**data)
        except Exception:
            return None


@dataclass
class OCRConfig:
    """OCR engine and preprocessing settings."""

    engine: str = "rapidocr"  # "rapidocr" | "easyocr" | "tesseract"
    languages: list[str] = field(default_factory=lambda: ["de"])
    min_confidence: float = 0.60
    preprocess: bool = True
    preprocess_mode: str = "gray"  # "gray" (fast & accurate) | "threshold" | "clahe" | "none"
    threshold_value: int = 165
    upscale_factor: float = 1.5


@dataclass
class DedupConfig:
    """Subtitle deduplication settings."""

    similarity_threshold: float = 82.0  # 0..100
    min_chars: int = 3
    cooldown_seconds: float = 12.0
    history_size: int = 5
    stability_frames: int = 1  # Set to 2 to require 2 matching frames before speaking


@dataclass
class TTSConfig:
    """Text-to-Speech and audio queue settings."""

    engine: str = "auto"  # "auto" | "piper" | "edge"
    piper_model_path: str = str(MODELS_DIR / "de_DE-thorsten-medium.onnx")
    piper_female_model_path: str = str(MODELS_DIR / "de_DE-kerstin-medium.onnx")
    piper_speaker_id: int | None = None
    piper_length_scale: float = 0.92  # Clear articulation while still brisk (< 1.0)
    edge_voice: str = "de-DE-ConradNeural"
    edge_rate: str = "+18%"
    max_queue_size: int = 2
    drop_oldest_on_full: bool = True
    interrupt_on_new: bool = False  # False prevents choppy mid-sentence cutoffs


@dataclass
class WebConfig:
    """FastAPI server settings for mobile camera mode."""

    host: str = "0.0.0.0"
    port: int = 8000
    use_ssl: bool = False
    cert_dir: Path = BASE_DIR / "certs"


@dataclass
class AppConfig:
    """Top-level application configuration."""

    mode: str = "screen"  # "screen" | "web"
    fps: float = 5.0  # 200 ms capture interval
    pixel_diff_threshold: float = 2.0  # Mean grayscale diff (0..255) to trigger OCR
    roi: ScreenROI = field(default_factory=ScreenROI)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    web: WebConfig = field(default_factory=WebConfig)
    speaker_detection: bool = True
    strip_speaker_name: bool = True
    pitch_detection: bool = True
    audio_ducking: bool = True
    duck_level: float = 0.25
    debug: bool = False
