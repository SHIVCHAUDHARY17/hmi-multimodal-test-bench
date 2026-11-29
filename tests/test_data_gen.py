import json

import cv2
import numpy as np
import pytest
import soundfile as sf

from hmi_testbench.data_gen import (
    EXPECTED_FAILED_CHECKS,
    FAULTS,
    SYMBOL_NAMES,
    ScenarioConfig,
    draw_symbol,
    generate_scenario,
    random_config,
    reference_templates,
)
from hmi_testbench.data_gen.audio import cabin_noise, mix_at, synth_chime
from hmi_testbench.spec import CHIMES, FPS, SAMPLE_RATE, WARNINGS


def test_every_warning_has_a_drawable_symbol():
    assert set(SYMBOL_NAMES) == set(WARNINGS)
    for name in SYMBOL_NAMES:
        mask = draw_symbol(name, 64)
        assert mask.shape == (64, 64) and mask.dtype == np.uint8
        assert 0.05 < (mask > 0).mean() < 0.6


def test_unknown_symbol_is_rejected():
    with pytest.raises(ValueError, match="unknown symbol"):
        draw_symbol("airbag", 64)


def test_templates_are_mutually_distinct():
    templates = reference_templates(64)
    for a in SYMBOL_NAMES:
        for b in SYMBOL_NAMES:
            if a != b:
                score = cv2.matchTemplate(templates[a], templates[b], cv2.TM_CCOEFF_NORMED).max()
                assert score < 0.6, (a, b, score)


@pytest.mark.parametrize("name", list(CHIMES))
def test_chime_duration_and_frequency_follow_spec(name):
    spec = CHIMES[name]
    y = synth_chime(spec, SAMPLE_RATE)
    assert len(y) == pytest.approx(spec.duration_ms / 1000 * SAMPLE_RATE, abs=2)
    spectrum = np.abs(np.fft.rfft(y))
    peak_hz = np.argmax(spectrum) * SAMPLE_RATE / len(y)
    assert peak_hz == pytest.approx(spec.freq_hz, rel=0.02)


def test_cabin_noise_level_and_mix_position():
    rng = np.random.default_rng(1)
    noise = cabin_noise(1.0, SAMPLE_RATE, rng, rms=0.05)
    assert len(noise) == SAMPLE_RATE
    assert np.std(noise) == pytest.approx(0.05, rel=1e-3)
    mixed = mix_at(np.zeros(1000), np.ones(100), onset_s=500 / SAMPLE_RATE, sr=SAMPLE_RATE)
    assert mixed[:500].sum() == 0 and mixed[500:600].sum() == 100 and mixed[600:].sum() == 0


def test_fault_properties():
    base = dict(scenario_id="s", warning="brake")
    assert ScenarioConfig(**base).chime_played == "double_high"
    assert ScenarioConfig(**base, fault="missing_chime").chime_played is None
    assert ScenarioConfig(**base, fault="missing_symbol").symbol_shown is None
    assert ScenarioConfig(**base, fault="wrong_chime", substitute="single_low").chime_played == "single_low"
    assert ScenarioConfig(**base, fault="wrong_text", substitute="oil").text_shown == WARNINGS["oil"].text
    with pytest.raises(ValueError):
        ScenarioConfig(**base, fault="wrong_text")
    with pytest.raises(ValueError):
        ScenarioConfig(**base, fault="flicker")
    with pytest.raises(ValueError, match="sync click"):
        ScenarioConfig(**base, clock_offset_ms=450)
    with pytest.raises(ValueError, match="bracket"):
        ScenarioConfig(**base, onset_frame=5)


@pytest.mark.parametrize("fault", FAULTS)
def test_random_config_respects_fault(fault):
    rng = np.random.default_rng(7)
    for _ in range(20):
        cfg = random_config("s", "seatbelt", fault, rng)
        if fault == "delayed_chime":
            assert cfg.latency_ms >= 400
        else:
            assert 0 <= cfg.latency_ms <= 150
        if fault == "wrong_chime":
            assert cfg.chime_played != WARNINGS["seatbelt"].chime
        if fault == "wrong_text":
            assert cfg.text_shown != WARNINGS["seatbelt"].text
        assert cfg.sync_s[0] < cfg.onset_s and cfg.offset_s < cfg.sync_s[1] < cfg.duration_s


def test_generate_scenario_writes_consistent_files(tmp_path):
    cfg = ScenarioConfig("s1", "oil", fault="delayed_chime", latency_ms=500.0, seed=3)
    files = generate_scenario(cfg, tmp_path)

    cap = cv2.VideoCapture(str(files.video))
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == round(cfg.duration_s * FPS)
    cap.release()

    audio, sr = sf.read(files.audio)
    assert sr == SAMPLE_RATE and len(audio) == round(cfg.duration_s * SAMPLE_RATE)

    truth = json.loads(files.truth.read_text(encoding="utf-8"))
    assert truth["stimulus"] == "oil_pressure_low"
    assert truth["text"]["content"] == "Öldruck zu niedrig"
    assert truth["chime"]["type"] == "single_low"
    assert truth["chime"]["onset_s"] == pytest.approx(cfg.onset_s + 0.5)
    assert truth["chime"]["audio_onset_s"] == pytest.approx(cfg.onset_s + 0.5)  # ideal clocks
    assert truth["expected_verdict"] == "FAIL"
    assert truth["expected_failed_checks"] == list(EXPECTED_FAILED_CHECKS["delayed_chime"])
