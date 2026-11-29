"""Video analysis: symbol recognition + OCR per frame -> visual events."""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from hmi_testbench.events import Event
from hmi_testbench.spec import LAYOUT, DisplayLayout
from hmi_testbench.visual.events import frames_to_events
from hmi_testbench.visual.ocr import TextReader
from hmi_testbench.visual.rectify import Rectifier
from hmi_testbench.visual.symbols import SymbolMatch, SymbolMatcher, brightness


@dataclass(frozen=True)
class FrameObservation:
    index: int
    time_s: float
    symbol: SymbolMatch
    text: str
    text_score: float
    brightness: float  # mean frame brightness, used to time sync flashes


@dataclass
class VisualResult:
    fps: float
    frames: list[FrameObservation] = field(default_factory=list)
    symbol_events: list[Event] = field(default_factory=list)
    text_events: list[Event] = field(default_factory=list)
    ocr_calls: int = 0
    marker_detections: int = 0  # fiducial detections used for the homography (0 = not rectified)


class _ChangeGate:
    """Re-runs an expensive detector only when the ROI content changed, i.e. when
    more than ``min_fraction`` of the pixels differ by more than ``pixel_delta``
    from the frame the cached result was computed on (sensor noise stays below)."""

    def __init__(self, detector, pixel_delta: int, min_fraction: float):
        self._detector = detector
        self._pixel_delta = pixel_delta
        self._min_fraction = min_fraction
        self._ref: np.ndarray | None = None
        self._cached = None
        self.calls = 0

    def __call__(self, roi: np.ndarray):
        gray = brightness(roi).astype(np.int16)
        if self._ref is None or (np.abs(gray - self._ref) > self._pixel_delta).mean() > self._min_fraction:
            self._ref, self._cached = gray, self._detector(roi)
            self.calls += 1
        return self._cached


class VisualAnalyzer:
    def __init__(
        self,
        matcher: SymbolMatcher,
        reader: TextReader,
        layout: DisplayLayout = LAYOUT,
        min_frames: int = 2,
        change_pixel_delta: int = 50,
        change_min_fraction: float = 0.002,
        flash_brightness: float = 80.0,
        rectify: bool = True,
    ):
        self.matcher = matcher
        self.reader = reader
        self.layout = layout
        self.min_frames = min_frames
        self._gate_args = (change_pixel_delta, change_min_fraction)
        self.flash_brightness = flash_brightness
        self.rectify = rectify

    def analyze(self, video_path: Path) -> VisualResult:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        match_symbol = _ChangeGate(self.matcher.match, *self._gate_args)
        read_text = _ChangeGate(self.reader.read, *self._gate_args)
        rectifier = Rectifier(self.layout) if self.rectify else None
        result = VisualResult(fps=fps)
        try:
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                level = float(brightness(frame).mean())
                if rectifier is not None:
                    frame = rectifier(frame)
                if level > self.flash_brightness:  # sync flash washes out the display
                    symbol, text, text_score = SymbolMatch(None, 0.0), "", 1.0
                else:
                    symbol = match_symbol(self.layout.symbol_roi.crop(frame))
                    text, text_score = read_text(self.layout.text_roi.crop(frame))
                result.frames.append(FrameObservation(index, index / fps, symbol, text, text_score, level))
                index += 1
        finally:
            cap.release()
        result.ocr_calls = read_text.calls
        result.marker_detections = rectifier.detections if rectifier else 0
        result.symbol_events = frames_to_events(
            [f.symbol.label for f in result.frames], [f.symbol.score for f in result.frames], fps, "symbol", self.min_frames
        )
        result.text_events = frames_to_events(
            [f.text for f in result.frames], [f.text_score for f in result.frames], fps, "text", self.min_frames
        )
        return result
