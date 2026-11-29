"""OCR of the cluster message line and tolerant text comparison."""

import re
from difflib import SequenceMatcher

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
    """Localises the bright text line inside the message ROI and runs the
    RapidOCR recogniser on the tight crop (detection stage skipped)."""

    def __init__(self, bright_threshold: int = 100, min_pixels: int = 30, pad: int = 6):
        self.bright_threshold = bright_threshold
        self.min_pixels = min_pixels
        self.pad = pad
        self._engine = RapidOCR()

    def read(self, roi_bgr: np.ndarray) -> tuple[str, float]:
        ys, xs = np.nonzero(brightness(roi_bgr) > self.bright_threshold)
        if len(xs) < self.min_pixels:
            return "", 1.0
        h, w = roi_bgr.shape[:2]
        crop = roi_bgr[
            max(ys.min() - self.pad, 0) : min(ys.max() + self.pad, h),
            max(xs.min() - self.pad, 0) : min(xs.max() + self.pad, w),
        ]
        result, _ = self._engine(np.ascontiguousarray(crop), use_det=False, use_cls=False, use_rec=True)
        if not result:
            return "", 0.0
        text, score = result[0]
        return text.strip(), float(score)
