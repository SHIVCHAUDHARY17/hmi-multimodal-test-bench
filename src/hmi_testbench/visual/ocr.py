"""OCR of the cluster message line and tolerant text comparison."""

import re
from difflib import SequenceMatcher

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from hmi_testbench.visual.symbols import brightness

_FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})


def normalize_text(text: str) -> str:
    """Lower-case, fold German umlauts and drop everything except letters/digits.

    The stock RapidOCR recogniser has no umlaut glyphs (``ü`` is read as ``u``),
    so both sides are folded before comparison.
    """
    return re.sub(r"[^a-z0-9]", "", text.lower().translate(_FOLD))


def text_similarity(observed: str, expected: str) -> float:
    """Best similarity (0..1) of ``expected`` against any window of ``observed``."""
    obs, exp = normalize_text(observed), normalize_text(expected)
    if not exp:
        return 1.0
    if exp in obs:
        return 1.0
    best = 0.0
    for width in {max(1, len(exp) - 1), len(exp), len(exp) + 1}:
        for start in range(max(1, len(obs) - width + 1)):
            best = max(best, SequenceMatcher(None, obs[start : start + width], exp).ratio())
    return best


def text_contains(observed: str, expected: str, min_ratio: float = 0.85) -> bool:
    return text_similarity(observed, expected) >= min_ratio


class TextReader:
    """Localises the text line inside the message ROI and runs the RapidOCR
    recogniser on the tight crop (detection stage skipped).

    Localisation: a white top-hat keeps thin bright strokes and removes smooth
    brightness such as glare or exposure gradients; strokes are merged
    horizontally into line blobs and the blob with the most stroke pixels is the
    message line (isolated specks from moire or noise are ignored)."""

    def __init__(self, stroke_threshold: int = 50, min_pixels: int = 60, min_width: int = 24, pad: int = 6):
        self.stroke_threshold = stroke_threshold
        self.min_pixels = min_pixels
        self.min_width = min_width
        self.pad = pad
        self._engine = RapidOCR()
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))

    def _text_line(self, roi_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        """(x, y, w, h) of the message line in ROI pixels, or None if there is no text."""
        strokes = cv2.morphologyEx(brightness(roi_bgr), cv2.MORPH_TOPHAT, self._tophat_kernel) > self.stroke_threshold
        lines = cv2.dilate(strokes.astype(np.uint8), self._line_kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(lines)
        if count < 2:
            return None
        stroke_pixels = np.bincount(labels[strokes], minlength=count)[1:]
        best = 1 + int(np.argmax(stroke_pixels))
        x, y, w, h, _ = stats[best]
        if stroke_pixels[best - 1] < self.min_pixels or w < self.min_width:
            return None
        return x, y, w, h

    def read(self, roi_bgr: np.ndarray) -> tuple[str, float]:
        line = self._text_line(roi_bgr)
        if line is None:
            return "", 1.0
        x, y, w, h = line
        rh, rw = roi_bgr.shape[:2]
        crop = roi_bgr[max(y - self.pad, 0) : min(y + h + self.pad, rh), max(x - self.pad, 0) : min(x + w + self.pad, rw)]
        result, _ = self._engine(np.ascontiguousarray(crop), use_det=False, use_cls=False, use_rec=True)
        if not result:
            return "", 0.0
        text, score = result[0]
        return text.strip(), float(score)
