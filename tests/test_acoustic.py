import numpy as np
import pytest
import soundfile as sf

from hmi_testbench.acoustic import UNKNOWN, Pulse, analyze_audio, analyze_file, classify_chime
from hmi_testbench.data_gen.audio import cabin_noise, mix_at, synth_chime
from hmi_testbench.spec import CHIMES, SAMPLE_RATE


def _ideal_pulses(spec, onset=1.0):
    period = (spec.pulse_ms + spec.gap_ms) / 1000
    return [Pulse(onset + i * period, onset + i * period + spec.pulse_ms / 1000, spec.freq_hz) for i in range(spec.pulses)]


def _clip(name, onset_s, noise_rms, seed):
    rng = np.random.default_rng(seed)
    noise = cabin_noise(4.0, SAMPLE_RATE, rng, rms=noise_rms)
    return noise if name is None else mix_at(noise, synth_chime(CHIMES[name], SAMPLE_RATE), onset_s, SAMPLE_RATE)


@pytest.mark.parametrize("name", list(CHIMES))
def test_classify_ideal_patterns(name):
    spec = CHIMES[name]
    assert classify_chime(spec.freq_hz, _ideal_pulses(spec)) == name


def test_classify_rejects_off_spec_patterns():
    spec = CHIMES["double_high"]
    assert classify_chime(1500, _ideal_pulses(spec)) == UNKNOWN  # wrong pitch
    assert classify_chime(spec.freq_hz, _ideal_pulses(spec)[:1]) == UNKNOWN  # missing pulse
    long_pulses = [Pulse(1.0, 1.5, spec.freq_hz), Pulse(1.6, 2.1, spec.freq_hz)]
    assert classify_chime(spec.freq_hz, long_pulses) == UNKNOWN  # pulses too long


@pytest.mark.parametrize("name", list(CHIMES))
@pytest.mark.parametrize("noise_rms", [0.02, 0.08])
def test_detects_classifies_and_times_each_chime(name, noise_rms):
    onset = 1.337
    result = analyze_audio(_clip(name, onset, noise_rms, seed=4), SAMPLE_RATE)
    [event] = result.events
    assert event.label == name
    assert event.details["pulses"] == CHIMES[name].pulses
    assert event.details["freq_hz"] == pytest.approx(CHIMES[name].freq_hz, rel=0.02)
    assert abs(event.onset_s - onset) < 0.008
    assert event.confidence > 0.5


@pytest.mark.parametrize("seed", range(5))
def test_no_false_alarm_on_cabin_noise(seed):
    assert analyze_audio(_clip(None, 0, 0.08, seed), SAMPLE_RATE).events == []


def test_two_chimes_are_separate_events():
    y = _clip("single_low", 0.5, 0.05, seed=9)
    y = mix_at(y, synth_chime(CHIMES["triple_mid"], SAMPLE_RATE), 2.5, SAMPLE_RATE)
    events = analyze_audio(y, SAMPLE_RATE).events
    assert [e.label for e in events] == ["single_low", "triple_mid"]


def test_analyze_file_reads_wav(tmp_path):
    path = tmp_path / "chime.wav"
    sf.write(path, _clip("double_low", 2.0, 0.04, seed=2).astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    result = analyze_file(path)
    assert result.sr == SAMPLE_RATE
    assert [e.label for e in result.events] == ["double_low"]
    assert result.spectrogram_db.shape[1] == len(result.times) == len(result.band_db)
