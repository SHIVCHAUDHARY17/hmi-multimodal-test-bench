"""Visual analysis: symbol recognition, OCR and visual event extraction."""

from hmi_testbench.visual.ocr import TextReader, normalize_text, text_contains, text_similarity
from hmi_testbench.visual.pipeline import FrameObservation, VisualAnalyzer, VisualResult
from hmi_testbench.visual.symbols import SymbolMatch, SymbolMatcher

__all__ = [
    "FrameObservation",
    "SymbolMatch",
    "SymbolMatcher",
    "TextReader",
    "VisualAnalyzer",
    "VisualResult",
    "normalize_text",
    "text_contains",
    "text_similarity",
]
