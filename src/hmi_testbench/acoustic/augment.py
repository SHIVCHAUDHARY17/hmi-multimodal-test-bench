"""Acoustic augmentation for chime classifier training and robustness benchmarks.

A training example is a 1 s window as the classifier sees it in the pipeline:
the chime (or nothing, class ``none``) starts near the pre-roll point and is
degraded by speaker EQ, room reverb, pitch drift, random gain and cabin noise
at a target SNR.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import signal

from hmi_testbench.acoustic.features import MelConfig
from hmi_testbench.data_gen.audio import cabin_noise, synth_chime
from hmi_testbench.spec import CHIMES, ChimeSpec

NONE = "none"
CLASSES = (NONE, *CHIMES)


@dataclass(frozen=True)
class AugmentConfig:
    snr_db: tuple[float, float] = (-5.0, 20.0)
    rt60_s: tuple[float, float] = (0.0, 0.4)
    eq_db: float = 6.0  # max deviation of the random speaker response
    highpass_hz: tuple[float, float] = (150.0, 500.0)  # small speaker low-frequency roll-off
    lowpass_hz: float | None = None  # band limit (e.g. 3400 Hz for a telephone-grade path)
    pitch_drift: float = 0.03
    timing_jitter: float = 0.1  # relative pulse/gap length variation
    gain_db: tuple[float, float] = (-12.0, 6.0)
    onset_jitter_s: tuple[float, float] = (-0.05, 0.15)  # chime onset relative to the pre-roll point
    broadband_noise: tuple[float, float] = (0.0, 0.6)  # share of pink (wind/road) noise in the cabin noise


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.normal(size=n))
    spectrum /= np.sqrt(np.maximum(np.arange(len(spectrum)), 1))
    noise = np.fft.irfft(spectrum, n)
    return noise / (np.std(noise) + 1e-12)


def room_impulse_response(rt60_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Direct path + exponentially decaying diffuse tail (60 dB decay after ``rt60_s``)."""
    n = max(1, round(rt60_s * sr))
    t = np.arange(n) / sr
    tail = rng.normal(size=n) * np.exp(-6.9 * t / max(rt60_s, 1e-3)) * 0.3
    tail[: round(0.003 * sr)] = 0.0  # first reflections arrive a few ms after the direct sound
    tail[0] = 1.0
    return tail


def speaker_eq(y: np.ndarray, sr: int, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """Random smooth frequency response (log-spaced control points) + high-pass roll-off."""
    spectrum = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    points = np.geomspace(100, sr / 2, 8)
    gains_db = rng.uniform(-cfg.eq_db, cfg.eq_db, len(points))
    curve = np.interp(np.log(np.maximum(freqs, 1.0)), np.log(points), gains_db)
    out = np.fft.irfft(spectrum * 10 ** (curve / 20), len(y))
    sos = signal.butter(2, rng.uniform(*cfg.highpass_hz), btype="highpass", fs=sr, output="sos")
    out = signal.sosfilt(sos, out)
    if cfg.lowpass_hz:
        out = signal.sosfilt(signal.butter(4, cfg.lowpass_hz, fs=sr, output="sos"), out)
    return out


def make_example(
    label: str,
    rng: np.random.Generator,
    cfg: AugmentConfig,
    mel: MelConfig = MelConfig(),
    chimes: dict[str, ChimeSpec] = CHIMES,
) -> np.ndarray:
    """One degraded 1 s window containing chime ``label`` from ``chimes`` (or only noise for ``none``)."""
    sr, n = mel.sr, mel.window_samples
    clean = np.zeros(n)
    if label != NONE:
        spec = chimes[label]
        jitter = 1 + rng.uniform(-cfg.timing_jitter, cfg.timing_jitter)
        spec = replace(
            spec,
            freq_hz=spec.freq_hz * (1 + rng.uniform(-cfg.pitch_drift, cfg.pitch_drift)),
            pulse_ms=spec.pulse_ms * jitter,
            gap_ms=spec.gap_ms * jitter,
        )
        chime = speaker_eq(synth_chime(spec, sr), sr, cfg, rng)
        rt60 = rng.uniform(*cfg.rt60_s)
        if rt60 > 0.01:
            chime = signal.fftconvolve(chime, room_impulse_response(rt60, sr, rng))
        start = round((mel.pre_roll_s + rng.uniform(*cfg.onset_jitter_s)) * sr)
        end = min(n, start + len(chime))
        clean[start:end] = chime[: end - start]

    share = rng.uniform(*cfg.broadband_noise)
    noise = (1 - share) * cabin_noise(n / sr, sr, rng, rms=1.0) + share * pink_noise(n, rng)
    noise /= np.std(noise)
    if label == NONE:
        y = noise * 0.05
    else:
        active = clean[np.abs(clean) > 1e-4]
        chime_power = np.mean(active**2)
        snr = rng.uniform(*cfg.snr_db)
        y = clean + noise * np.sqrt(chime_power / 10 ** (snr / 10))
    gain = 10 ** (rng.uniform(*cfg.gain_db) / 20)
    return (y * gain / (np.max(np.abs(y)) + 1e-12) * 0.5).astype(np.float32)
