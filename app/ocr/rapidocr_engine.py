"""Local OCR engine implementations (RapidOCR default, EasyOCR & Tesseract optional)."""

from __future__ import annotations

import logging
import re

import numpy as np

from app.config import OCRConfig
from app.ocr.base import BaseOCR, OCRResult

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_LATIN_LETTER_RE = re.compile(r"[A-Za-zÄÖÜäöüß]")
_NON_LATIN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]")
# Fix RapidOCR reading German 'ß' as capital 'B' inside/at end of lowercase words (e.g. ScheiB -> Scheiß)
_ESZETT_FIX_RE = re.compile(r"(?<=[a-zäöü])B(?=[a-zäöü\s.,!?']|$)")


def _fix_german_ocr_artifacts(text: str) -> str:
    return _ESZETT_FIX_RE.sub("ß", text)


def _is_plausible_german_text(text: str) -> bool:
    """Reject CJK/Cyrillic/symbol hallucinations from game background textures."""
    if not text or _NON_LATIN_SCRIPT_RE.search(text):
        return False
    letters = len(_LATIN_LETTER_RE.findall(text))
    return letters >= 2


def _clean_ocr_text(lines: list[str]) -> str:
    joined = " ".join(part.strip() for part in lines if part and part.strip())
    return _fix_german_ocr_artifacts(_WHITESPACE_RE.sub(" ", joined).strip())


def _group_boxes_into_lines(items: list[tuple[Any, str, float]]) -> list[str]:
    """Group OCR boxes that share the same vertical line and sort left-to-right."""
    if not items:
        return []

    def _bounds(box: Any) -> tuple[float, float, float]:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        y_center = (min(ys) + max(ys)) * 0.5
        height = max(1.0, max(ys) - min(ys))
        return y_center, min(xs), height

    enriched = []
    for box, text, _score in items:
        yc, x_min, h = _bounds(box)
        enriched.append((yc, x_min, h, text.strip()))

    enriched.sort(key=lambda t: (t[0], t[1]))

    rows: list[list[tuple[float, float, float, str]]] = []
    for entry in enriched:
        if not rows:
            rows.append([entry])
            continue
        prev_yc, _, prev_h, _ = rows[-1][0]
        if abs(entry[0] - prev_yc) <= max(prev_h, entry[2]) * 0.6:
            rows[-1].append(entry)
        else:
            rows.append([entry])

    grouped_lines: list[str] = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        line_text = _fix_german_ocr_artifacts(_WHITESPACE_RE.sub(" ", " ".join(t[3] for t in row)).strip())
        if line_text:
            grouped_lines.append(line_text)
    return grouped_lines


class WindowsOCREngine(BaseOCR):
    """Ultra-fast (~15-30 ms) native Windows 10/11 German (de-DE) OCR via winocr."""

    def __init__(self, config: OCRConfig) -> None:
        super().__init__(config)
        import winocr
        from winrt.windows.media.ocr import OcrEngine

        self._winocr = winocr
        langs = [l.language_tag for l in OcrEngine.available_recognizer_languages]
        self._lang = next((l for l in langs if l.startswith("de")), langs[0] if langs else "en-US")
        logger.info("Initialized Windows native OCR engine (lang=%s).", self._lang)

    def extract_text(self, image: np.ndarray) -> OCRResult:
        import cv2
        from PIL import Image

        # Threshold bright text and invert onto pure white background for Windows OCR
        if len(image.shape) == 3 and image.shape[2] >= 3:
            bright = np.max(image[:, :, :3], axis=2)
        else:
            bright = image
        _, binary = cv2.threshold(bright, 170, 255, cv2.THRESH_BINARY)
        inv = 255 - binary
        pil_img = Image.fromarray(inv)

        res = self._winocr.recognize_pil_sync(pil_img, self._lang)
        raw_lines = [line.get("text", "").strip() for line in res.get("lines", []) if line.get("text", "").strip()]
        valid_lines = [ln for ln in raw_lines if _is_plausible_german_text(ln)]
        if not valid_lines:
            return OCRResult(text="", confidence=0.0, lines=[])
        return OCRResult(text=_clean_ocr_text(valid_lines), confidence=0.95, lines=valid_lines)


class RapidOCREngine(BaseOCR):
    """Fast local CPU OCR using rapidocr-onnxruntime."""

    def __init__(self, config: OCRConfig) -> None:
        super().__init__(config)
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR()
        logger.info("Initialized RapidOCR engine.")

    def extract_text(self, image: np.ndarray) -> OCRResult:
        prepared = self.prepare_image(image)
        result, _ = self._ocr(prepared)
        if not result:
            return OCRResult(text="", confidence=0.0)

        valid_items: list[tuple[Any, str, float]] = []
        confidences: list[float] = []
        boxes = []

        for item in result:
            # RapidOCR returns [box, text, score]
            if len(item) < 3:
                continue
            box, text, score = item[0], str(item[1]), float(item[2])
            if score >= self.config.min_confidence and _is_plausible_german_text(text):
                valid_items.append((box, text, score))
                confidences.append(score)
                boxes.append(box)

        grouped_lines = _group_boxes_into_lines(valid_items)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(
            text=_clean_ocr_text(grouped_lines),
            confidence=avg_conf,
            boxes=boxes,
            lines=grouped_lines,
        )


class EasyOCREngine(BaseOCR):
    """Optional EasyOCR engine (requires easyocr + torch)."""

    def __init__(self, config: OCRConfig) -> None:
        super().__init__(config)
        import easyocr

        self._reader = easyocr.Reader(config.languages, gpu=False)
        logger.info("Initialized EasyOCR engine for languages=%s.", config.languages)

    def extract_text(self, image: np.ndarray) -> OCRResult:
        prepared = self.prepare_image(image)
        results = self._reader.readtext(prepared)
        lines: list[str] = []
        confidences: list[float] = []
        boxes = []

        for box, text, score in results:
            if float(score) >= self.config.min_confidence and str(text).strip():
                lines.append(str(text))
                confidences.append(float(score))
                boxes.append(box)

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(text=_clean_ocr_text(lines), confidence=avg_conf, boxes=boxes)


class TesseractOCREngine(BaseOCR):
    """Optional pytesseract engine (requires Tesseract binary + deu traineddata)."""

    def __init__(self, config: OCRConfig) -> None:
        super().__init__(config)
        import pytesseract

        self._pytesseract = pytesseract
        logger.info("Initialized Tesseract OCR engine.")

    def extract_text(self, image: np.ndarray) -> OCRResult:
        prepared = self.prepare_image(image)
        text = self._pytesseract.image_to_string(prepared, lang="deu")
        cleaned = _clean_ocr_text(text.splitlines())
        return OCRResult(text=cleaned, confidence=1.0 if cleaned else 0.0)
