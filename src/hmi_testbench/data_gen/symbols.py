"""Simple, generic warning pictograms drawn with OpenCV primitives.

Each function returns a square uint8 mask (0 = background, 255 = stroke) so the
same drawing can be tinted for the display or used as a matching template.
"""

import cv2
import numpy as np


def _canvas(size: int) -> tuple[np.ndarray, int]:
    return np.zeros((size, size), np.uint8), max(2, round(size / 14))


def _p(size: int, x: float, y: float) -> tuple[int, int]:
    return round(x * size), round(y * size)


def _brake(size: int) -> np.ndarray:
    img, t = _canvas(size)
    c = _p(size, 0.5, 0.5)
    cv2.circle(img, c, round(0.27 * size), 255, t, cv2.LINE_AA)
    for start in (130, -50):
        cv2.ellipse(img, c, (round(0.42 * size),) * 2, 0, start, start + 100, 255, t, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.5, 0.33), _p(size, 0.5, 0.55), 255, t + 1, cv2.LINE_AA)
    cv2.circle(img, _p(size, 0.5, 0.65), max(2, t), 255, -1, cv2.LINE_AA)
    return img


def _oil(size: int) -> np.ndarray:
    img, t = _canvas(size)
    body = np.array([_p(size, *pt) for pt in [(0.30, 0.45), (0.78, 0.45), (0.86, 0.70), (0.30, 0.70)]])
    cv2.polylines(img, [body], True, 255, t, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.30, 0.50), _p(size, 0.10, 0.40), 255, t, cv2.LINE_AA)
    cv2.rectangle(img, _p(size, 0.48, 0.36), _p(size, 0.60, 0.45), 255, t, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.78, 0.50), _p(size, 0.92, 0.40), 255, t, cv2.LINE_AA)
    cv2.circle(img, _p(size, 0.10, 0.58), max(2, t), 255, -1, cv2.LINE_AA)
    return img


def _seatbelt(size: int) -> np.ndarray:
    img, t = _canvas(size)
    cv2.circle(img, _p(size, 0.50, 0.17), round(0.09 * size), 255, -1, cv2.LINE_AA)
    torso = np.array([_p(size, *pt) for pt in [(0.32, 0.88), (0.34, 0.38), (0.66, 0.38), (0.68, 0.88)]])
    cv2.polylines(img, [torso], False, 255, t, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.38, 0.40), _p(size, 0.70, 0.78), 255, t + 1, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.22, 0.88), _p(size, 0.78, 0.88), 255, t, cv2.LINE_AA)
    return img


def _battery(size: int) -> np.ndarray:
    img, t = _canvas(size)
    cv2.rectangle(img, _p(size, 0.12, 0.32), _p(size, 0.88, 0.80), 255, t, cv2.LINE_AA)
    cv2.rectangle(img, _p(size, 0.22, 0.22), _p(size, 0.34, 0.32), 255, -1, cv2.LINE_AA)
    cv2.rectangle(img, _p(size, 0.66, 0.22), _p(size, 0.78, 0.32), 255, -1, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.22, 0.55), _p(size, 0.38, 0.55), 255, t, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.30, 0.47), _p(size, 0.30, 0.63), 255, t, cv2.LINE_AA)
    cv2.line(img, _p(size, 0.62, 0.55), _p(size, 0.78, 0.55), 255, t, cv2.LINE_AA)
    return img


_DRAWERS = {"brake": _brake, "oil": _oil, "seatbelt": _seatbelt, "battery": _battery}

SYMBOL_NAMES = tuple(_DRAWERS)


def draw_symbol(name: str, size: int) -> np.ndarray:
    """Return the pictogram ``name`` as a ``size`` x ``size`` uint8 mask."""
    try:
        return _DRAWERS[name](size)
    except KeyError:
        raise ValueError(f"unknown symbol {name!r}; known: {', '.join(SYMBOL_NAMES)}") from None


def reference_templates(size: int = 64) -> dict[str, np.ndarray]:
    """Reference pictograms from the HMI spec, used by the template matcher."""
    return {name: draw_symbol(name, size) for name in SYMBOL_NAMES}
