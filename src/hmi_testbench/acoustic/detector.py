"""Warning-tone detection and classification.

1. STFT -> energy in the chime band (400-3000 Hz, above the cabin rumble).
2. Frames more than ``threshold_db`` above the band noise floor form tonal segments.
3. A segment becomes a *pulse* only if librosa's onset detector (spectral flux
   of the band-limited spectrogram) fires near its start, i.e. it has a sharp
   attack like a chime rather than a slow swell.
4. The pulse onset is refined to the -3 dB point of its rising edge, where the
   centred analysis window is half-covered by the tone (sub-frame accuracy).
5. Pulses closer than ``max_chime_gap_ms`` are grouped into one chime, which is
   classified against the tone catalogue by dominant frequency, pulse count and
   pulse duration.
"""

from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np

from hmi_testbench.events import Event
from hmi_testbench.spec import CHIMES, ChimeSpec

UNKNOWN = "unknown"


@dataclass(frozen=True)
class AcousticConfig:
    n_fft: int = 512
    hop_length: int = 64
    band_hz: tuple[float, float] = (400.0, 3000.0)
    threshold_db: float = 12.0
    min_pulse_ms: float = 40.0
    max_chime_gap_ms: float = 250.0
    onset_confirm_ms: float = 40.0
    freq_tolerance: float = 0.12
    duration_tolerance: float = 0.4


@dataclass(frozen=True)
class Pulse:
    onset_s: float
    offset_s: float
    freq_hz: float

    @property
    def duration_ms(self) -> float:
        return (self.offset_s - self.onset_s) * 1000


@dataclass
class AcousticResult:
    sr: int
    times: np.ndarray
    freqs: np.ndarray
    spectrogram_db: np.ndarray
    band_db: np.ndarray
    noise_floor_db: float
    onset_times: np.ndarray
    pulses: list[Pulse] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)


def classify_chime(
    freq_hz: float,
    pulses: list[Pulse],
    chimes: dict[str, ChimeSpec] = CHIMES,
    freq_tolerance: float = 0.12,
    duration_tolerance: float = 0.4,
) -> str:
    """Return the catalogue chime matching frequency, pulse count and pulse length."""
    mean_ms = float(np.mean([p.duration_ms for p in pulses]))
    for spec in chimes.values():
        if (
            abs(freq_hz - spec.freq_hz) <= freq_tolerance * spec.freq_hz
            and len(pulses) == spec.pulses
            and abs(mean_ms - spec.pulse_ms) <= duration_tolerance * spec.pulse_ms
        ):
            return spec.name
    return UNKNOWN


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_exclusive) index pairs of True runs."""
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def _peak_freq(power: np.ndarray, freqs: np.ndarray) -> float:
    """Peak frequency with parabolic interpolation on the log spectrum."""
    k = int(np.argmax(power))
    if 0 < k < len(power) - 1:
        a, b, c = np.log(power[k - 1 : k + 2] + 1e-20)
        denom = a - 2 * b + c
        k += 0.5 * (a - c) / denom if denom else 0.0
    return float(np.interp(k, np.arange(len(freqs)), freqs))


def _refined_onset(band_db: np.ndarray, times: np.ndarray, start: int, end: int) -> float:
    """Time where the rising edge reaches 3 dB below the pulse peak (linear interpolation)."""
    level = band_db[start:end].max() - 3.0
    j = start + int(np.argmax(band_db[start:end] >= level))
    if j == 0:
        return float(times[0])
    frac = (level - band_db[j - 1]) / (band_db[j] - band_db[j - 1])
    return float(times[j - 1] + frac * (times[j] - times[j - 1]))


def analyze_audio(
    y: np.ndarray, sr: int, chimes: dict[str, ChimeSpec] = CHIMES, config: AcousticConfig = AcousticConfig()
) -> AcousticResult:
    power = np.abs(librosa.stft(y, n_fft=config.n_fft, hop_length=config.hop_length)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=config.n_fft)
    times = librosa.frames_to_time(np.arange(power.shape[1]), sr=sr, hop_length=config.hop_length)
    band = (freqs >= config.band_hz[0]) & (freqs <= config.band_hz[1])
    band_power = power[band]
    band_db = 10 * np.log10(band_power.sum(axis=0) + 1e-12)
    noise_floor = float(np.median(band_db))

    envelope = librosa.onset.onset_strength(
        S=librosa.power_to_db(band_power), sr=sr, n_fft=config.n_fft, hop_length=config.hop_length
    )
    onset_times = librosa.onset.onset_detect(
        onset_envelope=envelope, sr=sr, hop_length=config.hop_length, units="time"
    )

    frame_s = config.hop_length / sr
    pulses = []
    for start, end in _runs(band_db > noise_floor + config.threshold_db):
        if (end - start) * frame_s * 1000 < config.min_pulse_ms:
            continue
        if not np.any(np.abs(onset_times - times[start]) <= config.onset_confirm_ms / 1000):
            continue
        onset = _refined_onset(band_db, times, start, end)
        freq = float(np.median([_peak_freq(band_power[:, k], freqs[band]) for k in range(start, end)]))
        pulses.append(Pulse(onset, onset + (end - start) * frame_s, freq))

    groups: list[list[Pulse]] = []
    for pulse in pulses:
        if groups and (pulse.onset_s - groups[-1][-1].offset_s) * 1000 <= config.max_chime_gap_ms:
            groups[-1].append(pulse)
        else:
            groups.append([pulse])

    events = []
    for group in groups:
        freq = float(np.median([p.freq_hz for p in group]))
        label = classify_chime(freq, group, chimes, config.freq_tolerance, config.duration_tolerance)
        first, last = group[0], group[-1]
        k0, k1 = np.searchsorted(times, [first.onset_s, last.offset_s])
        peak_bins = band_power[:, k0:k1].max(axis=1)
        tonality = float(np.sort(peak_bins)[-3:].sum() / (peak_bins.sum() + 1e-20))
        details = {
            "freq_hz": round(freq, 1),
            "pulses": len(group),
            "pulse_ms": round(float(np.mean([p.duration_ms for p in group])), 1),
        }
        events.append(Event("chime", label, first.onset_s, last.offset_s, tonality, details))

    return AcousticResult(
        sr=sr,
        times=times,
        freqs=freqs,
        spectrogram_db=librosa.power_to_db(power, ref=np.max),
        band_db=band_db,
        noise_floor_db=noise_floor,
        onset_times=onset_times,
        pulses=pulses,
        events=events,
    )


def analyze_file(path: Path, chimes: dict[str, ChimeSpec] = CHIMES, config: AcousticConfig = AcousticConfig()) -> AcousticResult:
    y, sr = librosa.load(path, sr=None, mono=True)
    return analyze_audio(y, int(sr), chimes, config)
