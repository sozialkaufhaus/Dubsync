"""Base OCR interface, image preprocessing, and engine factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.config import OCRConfig


@dataclass
class OCRResult:
    """Extracted text and metadata from a single frame."""

    text: str
    confidence: float = 0.0
    boxes: list[Any] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


def preprocess_subtitle_image(
    image: np.ndarray,
    upscale_factor: float = 1.5,
    mode: str = "gray",
    threshold_value: int = 165,
) -> np.ndarray:
    """Fast subtitle preprocessing: grayscale + linear upscale preserves anti-aliased edges."""
    if image is None or image.size == 0 or mode == "none":
        return image

    processed = image
    if mode == "gray":
        if len(processed.shape) == 3 and processed.shape[2] >= 3:
            processed = cv2.cvtColor(processed[:, :, :3], cv2.COLOR_BGR2GRAY)
        if upscale_factor and upscale_factor != 1.0:
            new_w = max(1, int(processed.shape[1] * upscale_factor))
            new_h = max(1, int(processed.shape[0] * upscale_factor))
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return processed

    if mode == "threshold":
        # Max-RGB keeps white subtitles AND colored speaker names (e.g. magenta/yellow) bright
        # while suppressing dark game backgrounds in < 0.5 ms.
        if len(processed.shape) == 3 and processed.shape[2] >= 3:
            bright = np.max(processed[:, :, :3], axis=2)
        else:
            bright = processed
        _, processed = cv2.threshold(bright, threshold_value, 255, cv2.THRESH_BINARY)
        if upscale_factor and upscale_factor != 1.0:
            new_w = max(1, int(processed.shape[1] * upscale_factor))
            new_h = max(1, int(processed.shape[0] * upscale_factor))
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return processed

    if upscale_factor and upscale_factor != 1.0:
        new_w = max(1, int(processed.shape[1] * upscale_factor))
        new_h = max(1, int(processed.shape[0] * upscale_factor))
        processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    if len(processed.shape) == 3 and processed.shape[2] >= 3:
        lab = cv2.cvtColor(processed[:, :, :3], cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        merged = cv2.merge((l_chan, a_chan, b_chan))
        processed = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    return processed


class BaseOCR(ABC):
    """Abstract base class for OCR engines."""

    def __init__(self, config: OCRConfig) -> None:
        self.config = config

    @abstractmethod
    def extract_text(self, image: np.ndarray) -> OCRResult:
        """Run OCR on a BGR/RGB numpy image and return cleaned text."""

    def prepare_image(self, image: np.ndarray) -> np.ndarray:
        if self.config.preprocess:
            return preprocess_subtitle_image(
                image,
                upscale_factor=self.config.upscale_factor,
                mode=self.config.preprocess_mode,
                threshold_value=self.config.threshold_value,
            )
        return image


def create_ocr_engine(config: OCRConfig) -> BaseOCR:
    """Instantiate the configured OCR engine."""
    engine = config.engine.lower().strip()
    if engine == "winocr":
        from app.ocr.rapidocr_engine import WindowsOCREngine

        return WindowsOCREngine(config)
    if engine == "rapidocr":
        from app.ocr.rapidocr_engine import RapidOCREngine

        return RapidOCREngine(config)
    if engine == "easyocr":
        from app.ocr.rapidocr_engine import EasyOCREngine

        return EasyOCREngine(config)
    if engine == "tesseract":
        from app.ocr.rapidocr_engine import TesseractOCREngine

        return TesseractOCREngine(config)
    raise ValueError(f"Unsupported OCR engine: {config.engine}")
