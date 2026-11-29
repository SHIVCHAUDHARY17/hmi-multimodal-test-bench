"""Warning-chime synthesis and cabin background noise."""

import numpy as np
from scipy import signal

from hmi_testbench.spec import ChimeSpec

_ATTACK_S = 0.004
_RELEASE_S = 0.015


def synth_chime(spec: ChimeSpec, sr: int, amplitude: float = 0.3) -> np.ndarray:
    """Pulsed tone (fundamental + weak 2nd harmonic) following the chime spec."""
    pulse_n = round(spec.pulse_ms / 1000 * sr)
    gap_n = round(spec.gap_ms / 1000 * sr)
    t = np.arange(pulse_n) / sr
    tone = np.sin(2 * np.pi * spec.freq_hz * t) + 0.25 * np.sin(2 * np.pi * 2 * spec.freq_hz * t)
    env = np.ones(pulse_n)
    attack, release = round(_ATTACK_S * sr), round(_RELEASE_S * sr)
    env[:attack] = np.linspace(0.0, 1.0, attack)
    env[-release:] = np.linspace(1.0, 0.0, release)
    env *= np.exp(-t * 2.5)
    pulse = amplitude * tone * env / 1.25
    out = np.zeros(spec.pulses * pulse_n + (spec.pulses - 1) * gap_n)
    for i in range(spec.pulses):
        start = i * (pulse_n + gap_n)
        out[start : start + pulse_n] = pulse
    return out


def synth_click(sr: int, rng: np.random.Generator, duration_ms: float = 2.0, amplitude: float = 0.8) -> np.ndarray:
    """Short broadband burst used as the acoustic sync marker."""
    n = max(2, round(duration_ms / 1000 * sr))
    return amplitude * np.clip(rng.normal(0.0, 0.5, n), -1, 1) * np.linspace(1.0, 0.3, n)


def cabin_noise(duration_s: float, sr: int, rng: np.random.Generator, rms: float = 0.05) -> np.ndarray:
    """Low-frequency rumble + engine hum + a little broadband hiss."""
    n = round(duration_s * sr)
    b, a = signal.butter(2, 250, fs=sr)
    rumble = signal.lfilter(b, a, rng.normal(size=n))
    rumble /= np.std(rumble) + 1e-12
    t = np.arange(n) / sr
    hum = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / k for k, f in enumerate((45, 90, 135), 1))
    hum /= np.std(hum)
    hiss = rng.normal(size=n)
    noise = rumble + 0.5 * hum + 0.15 * hiss
    return rms * noise / np.std(noise)


def mix_at(base: np.ndarray, clip: np.ndarray, onset_s: float, sr: int) -> np.ndarray:
    """Return ``base`` with ``clip`` added starting at ``onset_s`` (clipped to length)."""
    out = base.copy()
    start = round(onset_s * sr)
    end = min(len(out), start + len(clip))
    if 0 <= start < len(out):
        out[start:end] += clip[: end - start]
    return out
