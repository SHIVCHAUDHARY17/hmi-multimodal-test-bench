"""Multi-scale template matching for warning pictograms."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SymbolMatch:
    label: str | None  # None when the best score is below the acceptance threshold
    score: float


def brightness(image_bgr: np.ndarray) -> np.ndarray:
    """Per-pixel max over colour channels: telltale colour (red/amber/white) independent."""
    return image_bgr.max(axis=2) if image_bgr.ndim == 3 else image_bgr


class SymbolMatcher:
    def __init__(
        self,
        templates: dict[str, np.ndarray],
        scales: tuple[float, ...] = (0.8, 0.87, 0.93, 1.0, 1.07, 1.13, 1.2),
        threshold: float = 0.6,
    ):
        if not templates:
            raise ValueError("at least one template is required")
        self.threshold = threshold
        self._bank = [
            (name, cv2.resize(tmpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
            for name, tmpl in templates.items()
            for scale in scales
        ]

    def match(self, roi_bgr: np.ndarray) -> SymbolMatch:
        gray = brightness(roi_bgr)
        best_score, best_name = -1.0, None
        for name, tmpl in self._bank:
            if tmpl.shape[0] > gray.shape[0] or tmpl.shape[1] > gray.shape[1]:
                continue
            score = float(cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best_score, best_name = score, name
        return SymbolMatch(best_name if best_score >= self.threshold else None, best_score)
