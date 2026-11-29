from pathlib import Path

import pytest

from hmi_testbench.events import Event
from hmi_testbench.requirements import CHECKS, Observation, evaluate, evaluate_stimulus, load_requirements
from hmi_testbench.spec import CHIMES, WARNINGS

REQUIREMENTS_YAML = Path(__file__).resolve().parents[1] / "config" / "requirements.yaml"


@pytest.fixture(scope="module")
def requirements():
    return load_requirements(REQUIREMENTS_YAML)


@pytest.fixture(scope="module")
def brake_req(requirements):
    return next(r for r in requirements if r.id == "REQ-BRAKE-01")


def _obs(symbol="brake", text="Bremsflussigkeit prufen", chime="double_high", chime_onset=1.08):
    return Observation(
        symbol_events=[Event("symbol", symbol, 1.0, 3.0, 0.97)] if symbol else [],
        text_events=[Event("text", text, 1.0, 3.0, 0.99)] if text else [],
        chime_events=[Event("chime", chime, chime_onset, chime_onset + 0.4, 0.9, {"freq_hz": 2000, "pulses": 2, "pulse_ms": 150})]
        if chime
        else [],
    )


def test_catalogue_covers_every_warning_and_known_tones(requirements):
    assert {r.trigger for r in requirements} == {w.trigger for w in WARNINGS.values()}
    for req in requirements:
        assert req.chime in CHIMES
        assert req.symbol in WARNINGS
        assert req.max_latency_ms == 200


def test_pass_when_all_checks_hold(brake_req):
    result = evaluate(brake_req, _obs())
    assert result.verdict == "PASS"
    assert [c.name for c in result.checks] == list(CHECKS)
    assert result.latency_ms == pytest.approx(80)
    assert result.reason == "all checks passed"


@pytest.mark.parametrize(
    "observation, failed, fragment",
    [
        (_obs(symbol=None), ("symbol", "latency"), "'brake' not detected"),
        (_obs(symbol="oil"), ("symbol", "latency"), "seen: 'oil'"),
        (_obs(text="Bitte anschnallen"), ("text",), "no message containing 'Bremsflüssigkeit'"),
        (_obs(chime=None), ("chime", "latency"), "no warning chime detected"),
        (_obs(chime="single_low"), ("chime",), "detected 'single_low'"),
        (_obs(chime_onset=1.45), ("latency",), "450 ms exceeds ±200 ms"),
        (_obs(chime_onset=0.75), ("latency",), "-250 ms exceeds"),
    ],
)
def test_each_violation_fails_the_right_check(brake_req, observation, failed, fragment):
    result = evaluate(brake_req, observation)
    assert result.verdict == "FAIL"
    assert result.failed_checks == failed
    assert fragment in result.reason


def test_chime_is_associated_with_the_nearest_onset(brake_req):
    obs = _obs()
    early = Event("chime", "single_low", 0.2, 0.6, 0.9)
    result = evaluate(brake_req, Observation(obs.symbol_events, obs.text_events, [early, *obs.chime_events]))
    assert result.verdict == "PASS"


def test_evaluate_stimulus_selects_triggered_requirements(requirements):
    results = evaluate_stimulus(requirements, "brake_fluid_low", _obs())
    assert [r.requirement.id for r in results] == ["REQ-BRAKE-01"]
    assert evaluate_stimulus(requirements, "unknown_signal", _obs()) == []


def test_load_rejects_invalid_files(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("requirements:\n  - id: REQ-X\n    title: x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_requirements(bad)
    bad.write_text("something: else\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        load_requirements(bad)
    entry = "  - {id: R, title: t, trigger: x, symbol: brake, text_contains: a, chime: double_high, max_latency_ms: 200}\n"
    bad.write_text("requirements:\n" + entry * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_requirements(bad)
