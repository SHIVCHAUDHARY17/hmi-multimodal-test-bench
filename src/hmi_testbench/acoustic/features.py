"""Log-mel features shared by CNN training and ONNX inference."""

from dataclasses import asdict, dataclass

import librosa
import numpy as np


@dataclass(frozen=True)
class MelConfig:
    sr: int = 16_000
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 64
    fmin: float = 100.0
    fmax: float = 6000.0
    window_s: float = 1.0  # analysis window handed to the classifier
    pre_roll_s: float = 0.1  # window starts this long before the detected onset

    @property
    def window_samples(self) -> int:
        return round(self.window_s * self.sr)

    @property
    def frames(self) -> int:
        return 1 + self.window_samples // self.hop_length

    def to_dict(self) -> dict:
        return asdict(self)


def log_mel(y: np.ndarray, cfg: MelConfig = MelConfig()) -> np.ndarray:
    """(n_mels, frames) float32 in [0, 1]: dB relative to the clip maximum, 80 dB range.

    Normalising to the clip maximum makes the feature independent of playback gain."""
    mel = librosa.feature.melspectrogram(
        y=np.asarray(y, np.float32), sr=cfg.sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
        n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax,
    )
    db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    return ((db + 80.0) / 80.0).astype(np.float32)


def window_at(y: np.ndarray, onset_s: float, cfg: MelConfig = MelConfig()) -> np.ndarray:
    """Fixed-length window starting ``pre_roll_s`` before ``onset_s`` (zero-padded at the edges)."""
    start = round((onset_s - cfg.pre_roll_s) * cfg.sr)
    out = np.zeros(cfg.window_samples, np.float32)
    lo, hi = max(start, 0), min(start + cfg.window_samples, len(y))
    if hi > lo:
        out[lo - start : hi - start] = y[lo:hi]
    return out
