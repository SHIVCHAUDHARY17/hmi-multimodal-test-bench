"""Renders synthetic instrument-cluster frames (dark display, two gauges,
a central warning pictogram and a message line)."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hmi_testbench.data_gen.symbols import draw_symbol
from hmi_testbench.spec import FRAME_SIZE, LAYOUT, MARKER_DICT, DisplayLayout

FONT_PATH = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
_BG = (14, 12, 10)
_GAUGE = (90, 90, 90)
_TEXT = (235, 235, 235)
_GAUGE_CENTERS = ((130, 165), (510, 165))
_GAUGE_RADIUS = 92
_FLASH_LEVEL = 225.0


@dataclass(frozen=True)
class FrameState:
    speed_kmh: float
    rpm: float
    symbol: str | None = None
    symbol_color: tuple[int, int, int] = (0, 0, 255)
    symbol_scale: float = 1.0
    symbol_offset: tuple[int, int] = (0, 0)
    text: str | None = None
    flash: float = 0.0  # fraction of the exposure during which the sync flash is on


def _needle_end(center, value, vmax, radius):
    angle = np.deg2rad(225 - 270 * min(value / vmax, 1.0))
    return (round(center[0] + radius * np.cos(angle)), round(center[1] - radius * np.sin(angle)))


class ClusterRenderer:
    def __init__(self, layout: DisplayLayout = LAYOUT, size: tuple[int, int] = FRAME_SIZE):
        self.layout = layout
        self.width, self.height = size
        self._font = ImageFont.truetype(str(FONT_PATH), layout.font_px)
        self._background = self._draw_background()

    def _draw_background(self) -> np.ndarray:
        img = np.full((self.height, self.width, 3), _BG, np.uint8)
        for center in _GAUGE_CENTERS:
            cv2.ellipse(img, center, (_GAUGE_RADIUS,) * 2, 0, 135, 405, _GAUGE, 2, cv2.LINE_AA)
            for i in range(11):
                outer = _needle_end(center, i, 10, _GAUGE_RADIUS - 4)
                inner = _needle_end(center, i, 10, _GAUGE_RADIUS - 14)
                cv2.line(img, inner, outer, _GAUGE, 2, cv2.LINE_AA)
        cv2.putText(img, "km/h", (110, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _GAUGE, 1, cv2.LINE_AA)
        cv2.putText(img, "x1000/min", (470, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _GAUGE, 1, cv2.LINE_AA)
        self._draw_fiducials(img)
        return img

    def _draw_fiducials(self, img: np.ndarray) -> None:
        """ArUco markers in the display corners so the bench can rectify the camera view."""
        lay, aruco = self.layout, cv2.aruco
        dictionary = aruco.getPredefinedDictionary(MARKER_DICT)
        q = lay.marker_quiet_zone
        for marker_id, (x, y) in lay.marker_origins().items():
            cv2.rectangle(img, (x - q, y - q), (x + lay.marker_size + q - 1, y + lay.marker_size + q - 1), (255, 255, 255), -1)
            marker = aruco.generateImageMarker(dictionary, marker_id, lay.marker_size)
            img[y : y + lay.marker_size, x : x + lay.marker_size] = marker[..., None]

    def _draw_text(self, img: np.ndarray, text: str) -> np.ndarray:
        pil = Image.fromarray(img[:, :, ::-1])
        ImageDraw.Draw(pil).text(self.layout.text_center, text, font=self._font, fill=_TEXT, anchor="mm")
        return np.asarray(pil)[:, :, ::-1].copy()

    def _draw_symbol(self, img: np.ndarray, state: FrameState) -> None:
        size = round(self.layout.symbol_size * state.symbol_scale)
        alpha = draw_symbol(state.symbol, size).astype(np.float32)[..., None] / 255.0
        cx = self.layout.symbol_center[0] + state.symbol_offset[0]
        cy = self.layout.symbol_center[1] + state.symbol_offset[1]
        x0, y0 = cx - size // 2, cy - size // 2
        patch = img[y0 : y0 + size, x0 : x0 + size].astype(np.float32)
        color = np.array(state.symbol_color, np.float32)
        img[y0 : y0 + size, x0 : x0 + size] = (patch * (1 - alpha) + color * alpha).astype(np.uint8)

    def render(self, state: FrameState, rng: np.random.Generator, noise_sigma: float = 3.0) -> np.ndarray:
        img = self._background.copy()
        (lc, rc) = _GAUGE_CENTERS
        cv2.line(img, lc, _needle_end(lc, state.speed_kmh, 260, 75), (40, 90, 230), 3, cv2.LINE_AA)
        cv2.line(img, rc, _needle_end(rc, state.rpm, 8000, 75), (40, 90, 230), 3, cv2.LINE_AA)
        cv2.putText(img, f"{state.speed_kmh:3.0f}", (100, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.0, _TEXT, 2, cv2.LINE_AA)
        if state.symbol is not None:
            self._draw_symbol(img, state)
        if state.text:
            img = self._draw_text(img, state.text)
        exposed = img.astype(np.float32)
        if state.flash > 0:
            exposed = (1.0 - state.flash) * exposed + state.flash * _FLASH_LEVEL
        noisy = exposed + noise_sigma * rng.standard_normal(img.shape, dtype=np.float32)
        return np.clip(noisy, 0, 255).astype(np.uint8)
