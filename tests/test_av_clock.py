from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hmi_testbench.av_clock import CalibrationError, ClockModel, click_onsets, estimate_clock, flash_onsets
from hmi_testbench.data_gen import ScenarioConfig, generate_scenario
from hmi_testbench.data_gen.audio import cabin_noise, mix_at, synth_chime, synth_click
from hmi_testbench.events import Event
from hmi_testbench.requirements import load_requirements
from hmi_testbench.runner import analyze_scenario
from hmi_testbench.spec import CHIMES, FPS, SAMPLE_RATE

REQUIREMENTS = load_requirements(Path(__file__).resolve().parents[1] / "config" / "requirements.yaml")


def test_clock_model_round_trip_and_event_mapping():
    clock = ClockModel(offset_s=-0.25, drift_ppm=400)
    t = np.array([0.0, 1.0, 4.5])
    assert clock.audio_to_video(clock.video_to_audio(t)) == pytest.approx(t)
    event = clock.event_to_video(Event("chime", "x", float(clock.video_to_audio(2.0)), 2.5, 0.9))
    assert event.onset_s == pytest.approx(2.0)


@pytest.mark.parametrize("fraction", [1.0, 0.75, 0.3, 0.1])
def test_flash_onset_has_sub_frame_resolution(fraction):
    base, peak = 20.0, 220.0
    b = np.full(50, base)
    b[10] = base + fraction * (peak - base)  # flash starts (1 - fraction) into frame 10
    b[11:13] = peak
    b[40:43] = peak
    onsets = flash_onsets(b, FPS)
    assert onsets[0] == pytest.approx((11 - fraction) / FPS, abs=1e-6)
    assert onsets[1] == pytest.approx(40 / FPS)


def test_no_flash_in_plain_video():
    assert flash_onsets(np.full(50, 20.0) + np.random.default_rng(0).normal(0, 1, 50), FPS) == []


def test_click_onsets_are_sample_accurate_and_ignore_chimes():
    rng = np.random.default_rng(3)
    y = cabin_noise(5.0, SAMPLE_RATE, rng, rms=0.08)
    y = mix_at(y, synth_chime(CHIMES["double_high"], SAMPLE_RATE), 2.0, SAMPLE_RATE)  # 4 kHz harmonic
    for t in (0.4123, 4.5311):
        y = mix_at(y, synth_click(SAMPLE_RATE, rng), t, SAMPLE_RATE)
    onsets = click_onsets(y, SAMPLE_RATE)
    assert onsets == pytest.approx([0.4123, 4.5311], abs=0.0005)
    assert click_onsets(cabin_noise(5.0, SAMPLE_RATE, rng), SAMPLE_RATE) == []


def test_estimate_clock_from_two_markers():
    truth = ClockModel(offset_s=0.183, drift_ppm=-350)
    video = [0.42, 4.51]
    est = estimate_clock(video, truth.video_to_audio(video))
    assert est.offset_s == pytest.approx(0.183, abs=1e-9)
    assert est.drift_ppm == pytest.approx(-350, abs=1e-3)
    with pytest.raises(CalibrationError, match="1 flash"):
        estimate_clock([0.4], [0.4, 4.5])


@pytest.mark.parametrize("offset_ms, drift_ppm", [(-300, 500), (-120, -500), (0, 0), (180, 250), (300, -500)])
def test_calibration_recovers_offset_and_drift(offset_ms, drift_ppm, visual_analyzer, tmp_path):
    cfg = ScenarioConfig("clk", "oil", sync_s=(0.4137, 4.5222), clock_offset_ms=offset_ms, clock_drift_ppm=drift_ppm, seed=4)
    outcome = analyze_scenario(generate_scenario(cfg, tmp_path), REQUIREMENTS, visual_analyzer)
    assert outcome.error is None
    assert outcome.clock.offset_s * 1000 == pytest.approx(offset_ms, abs=1.0)
    assert outcome.clock.drift_ppm == pytest.approx(drift_ppm, abs=300)
    assert outcome.results[0].latency_ms == pytest.approx(cfg.latency_ms, abs=5)


@pytest.mark.parametrize(
    "fault, latency_ms, offset_ms, drift_ppm, uncalibrated_verdict",
    [
        ("none", 100.0, 250.0, 400.0, "FAIL"),  # false alarm without calibration
        ("delayed_chime", 420.0, -300.0, -450.0, "PASS"),  # missed fault without calibration
    ],
)
def test_calibration_fixes_latency_verdicts(fault, latency_ms, offset_ms, drift_ppm, uncalibrated_verdict, visual_analyzer, tmp_path):
    cfg = ScenarioConfig("v", "seatbelt", fault=fault, latency_ms=latency_ms, seed=8)
    files = generate_scenario(replace(cfg, clock_offset_ms=offset_ms, clock_drift_ppm=drift_ppm), tmp_path)
    calibrated = analyze_scenario(files, REQUIREMENTS, visual_analyzer, calibrate_clock=True)
    raw = analyze_scenario(files, REQUIREMENTS, visual_analyzer, calibrate_clock=False)
    assert calibrated.diagnosis_correct, calibrated.results[0].reason
    assert raw.verdict == uncalibrated_verdict, raw.results[0].reason
    assert not raw.verdict_correct
