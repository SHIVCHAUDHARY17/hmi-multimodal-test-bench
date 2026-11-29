"""Acoustic analysis: warning-tone detection, onset timing and chime classification."""

from hmi_testbench.acoustic.detector import (
    UNKNOWN,
    AcousticConfig,
    AcousticResult,
    Pulse,
    analyze_audio,
    analyze_file,
    classify_chime,
)

__all__ = ["UNKNOWN", "AcousticConfig", "AcousticResult", "Pulse", "analyze_audio", "analyze_file", "classify_chime"]
