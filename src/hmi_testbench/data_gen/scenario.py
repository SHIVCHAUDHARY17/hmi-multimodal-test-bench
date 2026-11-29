"""Scenario generation: one triggered warning, optional injected fault,
MP4 video + WAV audio + ground-truth JSON."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from hmi_testbench.av_clock import ClockModel
from hmi_testbench.data_gen.audio import cabin_noise, mix_at, synth_chime, synth_click
from hmi_testbench.data_gen.camera import random_camera, capture
from hmi_testbench.data_gen.display import ClusterRenderer, FrameState
from hmi_testbench.spec import CHIMES, FPS, FRAME_SIZE, SAMPLE_RATE, WARNINGS

FAULTS = ("none", "missing_chime", "wrong_chime", "delayed_chime", "wrong_text", "missing_symbol")

# Requirement checks that must fail for each injected fault.
EXPECTED_FAILED_CHECKS: dict[str, tuple[str, ...]] = {
    "none": (),
    "missing_chime": ("chime", "latency"),
    "wrong_chime": ("chime",),
    "delayed_chime": ("latency",),
    "wrong_text": ("text",),
    "missing_symbol": ("symbol", "latency"),
}

SYNC_FLASH_S = 0.12


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str
    warning: str
    fault: str = "none"
    duration_s: float = 5.0
    onset_frame: int = 30
    display_frames: int = 50
    latency_ms: float = 60.0
    symbol_scale: float = 1.0
    symbol_offset: tuple[int, int] = (0, 0)
    noise_rms: float = 0.05
    substitute: str | None = None  # chime name (wrong_chime) or warning key (wrong_text)
    sync_s: tuple[float, float] = (0.4, 4.5)  # start/end flash + click, video timeline
    clock_offset_ms: float = 0.0  # audio clock vs video clock
    clock_drift_ppm: float = 0.0
    camera_severity: int = 0  # 0 = ideal camera, 1-3 = increasingly degraded capture
    seed: int = 0

    def __post_init__(self):
        if self.warning not in WARNINGS:
            raise ValueError(f"unknown warning {self.warning!r}")
        if self.fault not in FAULTS:
            raise ValueError(f"unknown fault {self.fault!r}")
        if self.fault in ("wrong_chime", "wrong_text") and self.substitute is None:
            raise ValueError(f"fault {self.fault!r} needs a substitute")
        if not (self.sync_s[0] + SYNC_FLASH_S < self.onset_s and self.offset_s < self.sync_s[1]):
            raise ValueError("sync markers must bracket the warning")
        if abs(self.clock_offset_ms) / 1000 + 0.01 > min(self.sync_s[0], self.duration_s - self.sync_s[1]):
            raise ValueError("clock offset would push a sync click out of the recording")

    @property
    def clock(self) -> ClockModel:
        return ClockModel(self.clock_offset_ms / 1000, self.clock_drift_ppm)

    @property
    def onset_s(self) -> float:
        return self.onset_frame / FPS

    @property
    def offset_s(self) -> float:
        return (self.onset_frame + self.display_frames) / FPS

    @property
    def symbol_shown(self) -> str | None:
        return None if self.fault == "missing_symbol" else self.warning

    @property
    def text_shown(self) -> str:
        key = self.substitute if self.fault == "wrong_text" else self.warning
        return WARNINGS[key].text

    @property
    def chime_played(self) -> str | None:
        if self.fault == "missing_chime":
            return None
        return self.substitute if self.fault == "wrong_chime" else WARNINGS[self.warning].chime

    @property
    def chime_onset_s(self) -> float | None:
        return None if self.chime_played is None else self.onset_s + self.latency_ms / 1000


def random_config(
    scenario_id: str,
    warning: str,
    fault: str,
    rng: np.random.Generator,
    max_clock_offset_ms: float = 0.0,
    max_clock_drift_ppm: float = 0.0,
    camera_severity: int = 0,
) -> ScenarioConfig:
    """Randomise timing, latency, symbol geometry, noise level and A/V clock error."""
    expected_chime = WARNINGS[warning].chime
    substitute = None
    if fault == "wrong_chime":
        substitute = str(rng.choice([c for c in CHIMES if c != expected_chime]))
    elif fault == "wrong_text":
        substitute = str(rng.choice([w for w in WARNINGS if w != warning]))
    latency = rng.uniform(400, 800) if fault == "delayed_chime" else rng.uniform(0, 150)
    return ScenarioConfig(
        scenario_id=scenario_id,
        warning=warning,
        fault=fault,
        onset_frame=int(rng.integers(25, 46)),
        display_frames=int(rng.integers(45, 61)),
        latency_ms=round(float(latency), 1),
        symbol_scale=round(float(rng.uniform(0.85, 1.15)), 3),
        symbol_offset=(int(rng.integers(-12, 13)), int(rng.integers(-12, 13))),
        noise_rms=round(float(rng.uniform(0.02, 0.08)), 4),
        substitute=substitute,
        sync_s=(round(0.4 + float(rng.uniform(0, 1 / FPS)), 4), round(4.5 + float(rng.uniform(0, 1 / FPS)), 4)),
        clock_offset_ms=round(float(rng.uniform(-max_clock_offset_ms, max_clock_offset_ms)), 1),
        clock_drift_ppm=round(float(rng.uniform(-max_clock_drift_ppm, max_clock_drift_ppm)), 1),
        camera_severity=camera_severity,
        seed=int(rng.integers(0, 2**31 - 1)),
    )


@dataclass(frozen=True)
class ScenarioFiles:
    video: Path
    audio: Path
    truth: Path


def ground_truth(cfg: ScenarioConfig) -> dict:
    warning = WARNINGS[cfg.warning]
    chime_onset = cfg.chime_onset_s
    return {
        "scenario_id": cfg.scenario_id,
        "stimulus": warning.trigger,
        "warning": cfg.warning,
        "fault": cfg.fault,
        "fps": FPS,
        "sample_rate": SAMPLE_RATE,
        "duration_s": cfg.duration_s,
        "symbol": {"label": cfg.symbol_shown, "onset_s": cfg.onset_s, "offset_s": cfg.offset_s},
        "text": {"content": cfg.text_shown, "onset_s": cfg.onset_s, "offset_s": cfg.offset_s},
        "chime": {
            "type": cfg.chime_played,
            "onset_s": chime_onset,
            "audio_onset_s": None if chime_onset is None else float(cfg.clock.video_to_audio(chime_onset)),
        },
        "latency_ms": None if chime_onset is None else cfg.latency_ms,
        "expected_verdict": "PASS" if cfg.fault == "none" else "FAIL",
        "expected_failed_checks": list(EXPECTED_FAILED_CHECKS[cfg.fault]),
        "clock": {"offset_ms": cfg.clock_offset_ms, "drift_ppm": cfg.clock_drift_ppm},
        "sync_s": list(cfg.sync_s),
        "config": asdict(cfg),
    }


def _flash_fraction(cfg: ScenarioConfig, frame: int) -> float:
    """Share of frame ``frame``'s exposure (global shutter, full frame period) lit by a sync flash."""
    start, end = frame / FPS, (frame + 1) / FPS
    lit = sum(max(0.0, min(end, t + SYNC_FLASH_S) - max(start, t)) for t in cfg.sync_s)
    return lit * FPS


def _write_video(cfg: ScenarioConfig, path: Path, rng: np.random.Generator) -> None:
    renderer = ClusterRenderer()
    camera = random_camera(cfg.camera_severity, rng)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, FRAME_SIZE)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    color = WARNINGS[cfg.warning].color_bgr
    try:
        for i in range(round(cfg.duration_s * FPS)):
            t = i / FPS
            active = cfg.onset_frame <= i < cfg.onset_frame + cfg.display_frames
            state = FrameState(
                speed_kmh=80 + 20 * np.sin(0.6 * t),
                rpm=2200 + 400 * np.sin(0.9 * t),
                symbol=cfg.symbol_shown if active else None,
                symbol_color=color,
                symbol_scale=cfg.symbol_scale,
                symbol_offset=cfg.symbol_offset,
                text=cfg.text_shown if active else None,
                flash=_flash_fraction(cfg, i),
            )
            writer.write(capture(renderer.render(state, rng), camera, rng))
    finally:
        writer.release()


def _write_audio(cfg: ScenarioConfig, path: Path, rng: np.random.Generator) -> None:
    """Every sound is placed on the audio clock, i.e. offset and drifted against the video."""
    audio = cabin_noise(cfg.duration_s, SAMPLE_RATE, rng, rms=cfg.noise_rms)
    for t in cfg.sync_s:
        audio = mix_at(audio, synth_click(SAMPLE_RATE, rng), float(cfg.clock.video_to_audio(t)), SAMPLE_RATE)
    if cfg.chime_played is not None:
        chime = synth_chime(CHIMES[cfg.chime_played], SAMPLE_RATE)
        audio = mix_at(audio, chime, float(cfg.clock.video_to_audio(cfg.chime_onset_s)), SAMPLE_RATE)
    sf.write(path, np.clip(audio, -1, 1).astype(np.float32), SAMPLE_RATE, subtype="PCM_16")


def generate_scenario(cfg: ScenarioConfig, out_dir: Path) -> ScenarioFiles:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    files = ScenarioFiles(
        video=out_dir / f"{cfg.scenario_id}.mp4",
        audio=out_dir / f"{cfg.scenario_id}.wav",
        truth=out_dir / f"{cfg.scenario_id}.json",
    )
    _write_video(cfg, files.video, rng)
    _write_audio(cfg, files.audio, rng)
    files.truth.write_text(json.dumps(ground_truth(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    return files
