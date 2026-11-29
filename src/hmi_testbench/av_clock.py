"""Camera/microphone clock alignment from sync markers.

On a HiL bench the camera and the audio interface run on separate clocks: the
audio timeline is offset (different start of recording) and drifts (sample
clock tolerance) against the video timeline. Each scenario therefore starts and
ends with a sync marker - a white flash on the display together with a short
broadband click. With the two marker onsets measured in both modalities,

    t_audio = offset + (1 + drift_ppm * 1e-6) * t_video

is solved for offset and drift, and acoustic event times are mapped back onto
the video timeline before any latency is checked.

Flash onsets are estimated with sub-frame resolution: a camera integrates light
over the exposure, so the first flash frame is only partly bright and its
brightness fraction tells how late in the frame the flash started.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal

from hmi_testbench.events import Event


class CalibrationError(RuntimeError):
    """Sync markers could not be found, so the recordings cannot be aligned."""


@dataclass(frozen=True)
class ClockModel:
    offset_s: float = 0.0  # audio time at video t = 0
    drift_ppm: float = 0.0  # audio clock rate error relative to the video clock

    @property
    def rate(self) -> float:
        return 1.0 + self.drift_ppm * 1e-6

    def video_to_audio(self, t_video):
        return self.offset_s + self.rate * np.asarray(t_video)

    def audio_to_video(self, t_audio):
        return (np.asarray(t_audio) - self.offset_s) / self.rate

    def event_to_video(self, event: Event) -> Event:
        return replace(
            event,
            onset_s=float(self.audio_to_video(event.onset_s)),
            offset_s=float(self.audio_to_video(event.offset_s)),
        )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def flash_onsets(frame_brightness: Sequence[float], fps: float, min_contrast: float = 50.0) -> list[float]:
    """Sub-frame onset times of full-screen flashes from per-frame mean brightness."""
    b = np.asarray(frame_brightness, float)
    if b.size == 0:
        return []
    base = float(np.median(b))
    if b.max() - base < min_contrast:
        return []
    onsets = []
    for start, end in _runs(b > base + 0.05 * (b.max() - base)):
        peak = b[start:end].max()
        fraction = float(np.clip((b[start] - base) / (peak - base), 0.0, 1.0))
        onsets.append((start + 1 - fraction) / fps)
    return onsets


def click_onsets(
    y: np.ndarray,
    sr: int,
    cutoff_hz: float = 6000.0,
    min_separation_s: float = 0.2,
    min_snr: float = 30.0,
) -> list[float]:
    """Onsets of broadband clicks: energy above ``cutoff_hz`` (above every chime
    harmonic in the tone catalogue), first sample over 25 % of the click peak."""
    sos = signal.butter(8, cutoff_hz, btype="highpass", fs=sr, output="sos")
    envelope = np.abs(signal.sosfiltfilt(sos, y))
    noise = np.median(envelope) / 0.6745 + 1e-12
    if envelope.max() < min_snr * noise:
        return []
    above = np.flatnonzero(envelope > 0.25 * envelope.max())
    starts = above[np.concatenate([[True], np.diff(above) > min_separation_s * sr])]
    return [float(i / sr) for i in starts]


def calibrate(frame_brightness: Sequence[float], fps: float, y: np.ndarray, sr: int) -> ClockModel:
    """Clock model from the flashes seen by the camera and the clicks heard by the microphone."""
    return estimate_clock(flash_onsets(frame_brightness, fps), click_onsets(y, sr))


def estimate_clock(video_times: Sequence[float], audio_times: Sequence[float]) -> ClockModel:
    """Least-squares fit of the audio timeline against the video timeline
    (exact for the two start/end markers)."""
    if len(video_times) != len(audio_times) or len(video_times) < 2:
        raise CalibrationError(
            f"need matching sync markers in both modalities, got {len(video_times)} flash(es) "
            f"and {len(audio_times)} click(s)"
        )
    slope, intercept = np.polyfit(np.asarray(video_times, float), np.asarray(audio_times, float), 1)
    return ClockModel(offset_s=float(intercept), drift_ppm=float((slope - 1.0) * 1e6))
