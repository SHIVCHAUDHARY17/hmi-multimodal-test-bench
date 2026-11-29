"""HMI specification shared by the simulated cluster and the test bench.

In a real project this information comes from the HMI specification
(warning catalogue, tone catalogue, display layout / camera calibration).
"""

from dataclasses import dataclass

import cv2
import numpy as np

FPS = 25
SAMPLE_RATE = 16_000
FRAME_SIZE = (640, 360)  # width, height


@dataclass(frozen=True)
class ChimeSpec:
    name: str
    freq_hz: float
    pulses: int
    pulse_ms: float
    gap_ms: float

    @property
    def duration_ms(self) -> float:
        return self.pulses * self.pulse_ms + (self.pulses - 1) * self.gap_ms


@dataclass(frozen=True)
class WarningSpec:
    symbol: str
    trigger: str
    text: str
    chime: str
    color_bgr: tuple[int, int, int]


CHIMES: dict[str, ChimeSpec] = {
    spec.name: spec
    for spec in (
        ChimeSpec("double_high", freq_hz=2000, pulses=2, pulse_ms=150, gap_ms=100),
        ChimeSpec("single_low", freq_hz=700, pulses=1, pulse_ms=400, gap_ms=0),
        ChimeSpec("triple_mid", freq_hz=1200, pulses=3, pulse_ms=100, gap_ms=80),
        ChimeSpec("double_low", freq_hz=700, pulses=2, pulse_ms=150, gap_ms=100),
    )
}

RED = (40, 40, 230)
AMBER = (0, 170, 255)

WARNINGS: dict[str, WarningSpec] = {
    spec.symbol: spec
    for spec in (
        WarningSpec("brake", "brake_fluid_low", "Bremsflüssigkeit prüfen", "double_high", RED),
        WarningSpec("oil", "oil_pressure_low", "Öldruck zu niedrig", "single_low", RED),
        WarningSpec("seatbelt", "seatbelt_unfastened", "Bitte anschnallen", "triple_mid", RED),
        WarningSpec("battery", "battery_not_charging", "Batterie wird nicht geladen", "double_low", AMBER),
    )
}


@dataclass(frozen=True)
class Roi:
    x: int
    y: int
    w: int
    h: int

    def crop(self, image):
        return image[self.y : self.y + self.h, self.x : self.x + self.w]


@dataclass(frozen=True)
class DisplayLayout:
    """Pixel geometry of the cluster as seen by the bench camera."""

    symbol_center: tuple[int, int] = (320, 150)
    symbol_size: int = 72
    symbol_roi: Roi = Roi(220, 50, 200, 200)
    text_center: tuple[int, int] = (320, 300)
    text_roi: Roi = Roi(80, 272, 480, 56)
    font_px: int = 26
    marker_size: int = 42  # ArUco 4x4 fiducials (ids 0-3: TL, TR, BR, BL)
    marker_quiet_zone: int = 6  # white border around each marker
    marker_inset: int = 20  # ArUco rejects markers closer than ~24 px to the image edge

    def marker_origins(self) -> dict[int, tuple[int, int]]:
        """Top-left pixel of each fiducial marker."""
        near = self.marker_inset + self.marker_quiet_zone
        far_x = FRAME_SIZE[0] - near - self.marker_size
        far_y = FRAME_SIZE[1] - near - self.marker_size
        return {0: (near, near), 1: (far_x, near), 2: (far_x, far_y), 3: (near, far_y)}

    def marker_corners(self) -> dict[int, np.ndarray]:
        """Marker corners in display pixels, in ArUco order (TL, TR, BR, BL)."""
        s = self.marker_size - 1
        return {
            i: np.array([(x, y), (x + s, y), (x + s, y + s), (x, y + s)], np.float32)
            for i, (x, y) in self.marker_origins().items()
        }


LAYOUT = DisplayLayout()
MARKER_DICT = cv2.aruco.DICT_4X4_50
