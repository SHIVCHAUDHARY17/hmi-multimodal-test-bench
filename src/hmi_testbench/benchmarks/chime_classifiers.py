"""Rule-based vs CNN chime classification over an SNR sweep and held-out degradations.

Each test window is what the classifier sees in the pipeline: 1 s of audio
starting shortly before a chime. The rule-based path runs the full DSP detector
on the window (no event or an off-spec event = wrong); the CNN classifies the
window directly.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from hmi_testbench.acoustic import analyze_audio
from hmi_testbench.acoustic.augment import NONE, AugmentConfig, make_example
from hmi_testbench.acoustic.cnn import CnnChimeClassifier
from hmi_testbench.acoustic.features import MelConfig
from hmi_testbench.plotting import plot_curves
from hmi_testbench.report import Section, Table, render_markdown
from hmi_testbench.spec import CHIMES

SNRS_DB = (20, 15, 10, 5, 0, -5, -10)
OFF_SPEC_PITCH = (0.8, 1.25)
CLEAN_CHANNEL = AugmentConfig(rt60_s=(0.0, 0.0), eq_db=0.0, pitch_drift=0.0, timing_jitter=0.0)
FULL_AUGMENTATION = AugmentConfig()
HELD_OUT = {
    "train-like (unseen seed)": AugmentConfig(),
    "strong reverb, RT60 0.6-1.0 s (train <= 0.4 s)": AugmentConfig(rt60_s=(0.6, 1.0)),
    "pitch drift +-6 % (train +-3 %)": AugmentConfig(pitch_drift=0.06),
    "telephone-band speaker 300-3400 Hz, +-10 dB EQ": AugmentConfig(highpass_hz=(300.0, 300.0), lowpass_hz=3400.0, eq_db=10.0),
    "SNR -15..-10 dB (train >= -5 dB)": AugmentConfig(snr_db=(-15.0, -10.0)),
}


@dataclass(frozen=True)
class Score:
    rule: float
    cnn: float


def rule_predict(y: np.ndarray, sr: int) -> str:
    events = analyze_audio(y, sr).events
    return max(events, key=lambda e: e.offset_s - e.onset_s).label if events else NONE


def evaluate(cfg: AugmentConfig, per_class: int, rng: np.random.Generator, cnn: CnnChimeClassifier,
             labels: tuple[str, ...] = tuple(CHIMES)) -> Score:
    mel = MelConfig()
    truth = [label for label in labels for _ in range(per_class)]
    clips = [make_example(label, rng, cfg, mel) for label in truth]
    rule = [rule_predict(c, mel.sr) for c in clips]
    cnn_pred = [label for label, _ in cnn.predict(clips)]
    return Score(
        rule=100.0 * np.mean([p == t for p, t in zip(rule, truth)]),
        cnn=100.0 * np.mean([p == t for p, t in zip(cnn_pred, truth)]),
    )


def evaluate_off_spec(per_class: int, rng: np.random.Generator, cnn: CnnChimeClassifier, factor: float) -> Score:
    """Catalogue patterns played at ``factor`` x the specified pitch (a faulty tone
    generator): correct means *not* accepted as any catalogue chime."""
    mel = MelConfig()
    off_spec = {name: replace(spec, freq_hz=spec.freq_hz * factor) for name, spec in CHIMES.items()}
    clips = [make_example(name, rng, CLEAN_CHANNEL, mel, off_spec) for name in CHIMES for _ in range(per_class)]
    rule = [rule_predict(c, mel.sr) for c in clips]
    cnn_pred = [label for label, _ in cnn.predict(clips)]
    return Score(
        rule=100.0 * np.mean([p not in CHIMES for p in rule]),
        cnn=100.0 * np.mean([p not in CHIMES for p in cnn_pred]),
    )


def run_chime_benchmark(per_class: int = 50, seed: int = 1234, cnn: CnnChimeClassifier | None = None) -> dict:
    cnn = cnn or CnnChimeClassifier()
    rng = np.random.default_rng(seed)
    sweep = {
        name: [evaluate(replace(cfg, snr_db=(snr, snr)), per_class, rng, cnn) for snr in SNRS_DB]
        for name, cfg in (("clean channel", CLEAN_CHANNEL), ("reverb + EQ + drift", FULL_AUGMENTATION))
    }
    held_out = {name: evaluate(cfg, per_class, rng, cnn) for name, cfg in HELD_OUT.items()}
    noise_only = evaluate(FULL_AUGMENTATION, per_class * 4, rng, cnn, labels=(NONE,))
    off_spec = {factor: evaluate_off_spec(per_class, rng, cnn, factor) for factor in OFF_SPEC_PITCH}
    return {"sweep": sweep, "held_out": held_out, "noise_only": noise_only, "off_spec": off_spec, "per_class": per_class}


def write_chime_report(result: dict, out_dir: Path) -> Path:
    sweep, n = result["sweep"], result["per_class"] * len(CHIMES)
    names = list(sweep)
    snr_table = Table(
        ["SNR", *(f"{who} - {name}" for name in names for who in ("rule", "CNN"))],
        [[f"{snr:+d} dB", *(f"{getattr(sweep[name][i], who):.0f} %" for name in names for who in ("rule", "cnn"))]
         for i, snr in enumerate(SNRS_DB)],
    )
    held_table = Table(["Held-out condition", "Rule-based", "CNN"], [
        [name, f"{s.rule:.1f} %", f"{s.cnn:.1f} %"] for name, s in result["held_out"].items()
    ])
    noise = result["noise_only"]
    held_table.rows.append(["noise only: correctly 'no chime'", f"{noise.rule:.1f} %", f"{noise.cnn:.1f} %"])
    for factor, s in result["off_spec"].items():
        held_table.rows.append([f"off-spec tone at {factor:g} x pitch: correctly rejected", f"{s.rule:.1f} %", f"{s.cnn:.1f} %"])
    plot = plot_curves(
        list(SNRS_DB),
        {f"{who} - {name}": [getattr(s, key) for s in sweep[name]]
         for name in names for who, key in (("rule", "rule"), ("CNN", "cnn"))},
        xlabel="SNR of chime vs. cabin noise [dB]",
        ylabel="chime classification accuracy [%]",
        out_path=out_dir / "chime_snr_sweep.png",
    )
    sections = [
        Section("SNR sweep", f"{n} windows per point (4 chime classes), cabin noise with a random share of "
                "broadband (pink) noise.", [snr_table]),
        Section("Held-out degradations", f"{n} windows per condition; conditions outside the training "
                "distribution of the CNN.", [held_table]),
    ]
    path = out_dir / "chime_classifiers.md"
    path.write_text(render_markdown("Chime classifier benchmark", sections) + f"\n![SNR sweep]({plot.name})\n",
                    encoding="utf-8")
    return path
