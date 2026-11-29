"""Features, augmentation and the shipped ONNX chime classifier (no PyTorch needed)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hmi_testbench.acoustic import UNKNOWN, analyze_audio
from hmi_testbench.acoustic.augment import CLASSES, NONE, AugmentConfig, make_example, room_impulse_response
from hmi_testbench.acoustic.cnn import CnnChimeClassifier
from hmi_testbench.acoustic.features import MelConfig, log_mel, window_at
from hmi_testbench.benchmarks.chime_classifiers import rule_predict
from hmi_testbench.data_gen import ScenarioConfig, generate_scenario
from hmi_testbench.data_gen.audio import cabin_noise, mix_at, synth_chime
from hmi_testbench.requirements import load_requirements
from hmi_testbench.runner import analyze_scenario
from hmi_testbench.spec import CHIMES, SAMPLE_RATE

MEL = MelConfig()


@pytest.fixture(scope="module")
def cnn():
    return CnnChimeClassifier()


def test_log_mel_shape_range_and_gain_invariance():
    y = synth_chime(CHIMES["triple_mid"], SAMPLE_RATE)
    window = window_at(np.concatenate([np.zeros(1600), y]), 0.1, MEL)
    feat = log_mel(window, MEL)
    assert feat.shape == (MEL.n_mels, MEL.frames) and feat.dtype == np.float32
    assert 0.0 <= feat.min() and feat.max() == pytest.approx(1.0)
    assert log_mel(window * 0.1, MEL) == pytest.approx(feat, abs=1e-4)


def test_window_at_pads_outside_the_recording():
    y = np.ones(SAMPLE_RATE)
    w = window_at(y, 0.05, MEL)  # starts 50 ms before t = 0
    assert len(w) == MEL.window_samples
    assert w[:800].sum() == 0 and w[800:].min() == 1


def test_augmentation_is_seeded_and_hits_target_snr():
    cfg = AugmentConfig(snr_db=(0.0, 0.0), rt60_s=(0.0, 0.0), eq_db=0.0, gain_db=(0.0, 0.0))
    a = make_example("single_low", np.random.default_rng(3), cfg)
    b = make_example("single_low", np.random.default_rng(3), cfg)
    assert np.array_equal(a, b) and len(a) == MEL.window_samples
    assert np.max(np.abs(make_example(NONE, np.random.default_rng(4), AugmentConfig()))) <= 1.0
    ir = room_impulse_response(0.5, SAMPLE_RATE, np.random.default_rng(0))
    tail = np.abs(ir[-800:]).max()
    assert ir[0] == 1.0 and tail < 0.003  # ~60 dB down at RT60


def test_shipped_model_metadata(cnn):
    assert cnn.classes == list(CLASSES)
    assert cnn.mel == MEL


@pytest.mark.parametrize("cfg_name, cfg", [
    ("clean", AugmentConfig(snr_db=(20.0, 20.0), rt60_s=(0.0, 0.0))),
    ("reverb, 0 dB SNR", AugmentConfig(snr_db=(0.0, 0.0), rt60_s=(0.3, 0.4))),
])
def test_cnn_classifies_degraded_windows(cnn, cfg_name, cfg):
    rng = np.random.default_rng(99)
    truth = [label for label in CLASSES for _ in range(10)]
    predictions = cnn.predict([make_example(label, rng, cfg) for label in truth])
    accuracy = np.mean([p == t for (p, _), t in zip(predictions, truth)])
    assert accuracy >= 0.95, cfg_name


def test_off_spec_tone_is_rejected_by_rules_but_not_by_cnn(cnn):
    """Documented limitation: the closed-set CNN maps a mistuned tone onto the nearest class."""
    off_spec = {name: replace(spec, freq_hz=spec.freq_hz * 1.25) for name, spec in CHIMES.items()}
    clip = make_example("double_high", np.random.default_rng(5), AugmentConfig(snr_db=(20.0, 20.0)), MEL, off_spec)
    assert rule_predict(clip, SAMPLE_RATE) == UNKNOWN
    assert cnn.predict([clip])[0][0] == "double_high"


def test_analyze_audio_relabels_events_with_cnn(cnn):
    rng = np.random.default_rng(2)
    y = mix_at(cabin_noise(3.0, SAMPLE_RATE, rng, rms=0.05), synth_chime(CHIMES["double_low"], SAMPLE_RATE), 1.2, SAMPLE_RATE)
    rule = analyze_audio(y, SAMPLE_RATE).events
    learned = analyze_audio(y, SAMPLE_RATE, classifier=cnn).events
    assert [e.label for e in rule] == [e.label for e in learned] == ["double_low"]
    assert learned[0].onset_s == rule[0].onset_s  # timing stays with the DSP detector
    assert learned[0].details["classifier"] == "cnn" and learned[0].confidence > 0.9
    with pytest.raises(ValueError, match="16000 Hz"):
        cnn.relabel(y, 8000, rule, UNKNOWN)


def test_pipeline_with_cnn_classifier_catches_wrong_chime(cnn, visual_analyzer, tmp_path):
    requirements = load_requirements(Path(__file__).resolve().parents[1] / "config" / "requirements.yaml")
    cfg = ScenarioConfig("cnn", "battery", fault="wrong_chime", substitute="single_low", clock_offset_ms=120, seed=6)
    outcome = analyze_scenario(generate_scenario(cfg, tmp_path), requirements, visual_analyzer, chime_classifier=cnn)
    assert outcome.diagnosis_correct, outcome.results[0].reason
    assert "detected 'single_low'" in outcome.results[0].reason
