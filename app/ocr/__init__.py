"""OCR package for extracting German subtitles from video frames."""

from app.ocr.base import BaseOCR, OCRResult, create_ocr_engine, preprocess_subtitle_image

__all__ = ["BaseOCR", "OCRResult", "create_ocr_engine", "preprocess_subtitle_image"]
