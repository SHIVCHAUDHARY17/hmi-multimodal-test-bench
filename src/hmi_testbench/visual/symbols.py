"""Multi-scale template matching for warning pictograms."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SymbolMatch:
    label: str | None  # None when the best score is below the acceptance threshold
    score: float
    candidate: str  # best-scoring template, even when rejected
    scale: float
    location: tuple[int, int]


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
            (name, scale, cv2.resize(tmpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
            for name, tmpl in templates.items()
            for scale in scales
        ]

    def match(self, roi_bgr: np.ndarray) -> SymbolMatch:
        gray = brightness(roi_bgr)
        best = (-1.0, "", 1.0, (0, 0))
        for name, scale, tmpl in self._bank:
            if tmpl.shape[0] > gray.shape[0] or tmpl.shape[1] > gray.shape[1]:
                continue
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED))
            if score > best[0]:
                best = (score, name, scale, loc)
        score, name, scale, loc = best
        return SymbolMatch(
            label=name if score >= self.threshold else None,
            score=float(score),
            candidate=name,
            scale=scale,
            location=loc,
        )
