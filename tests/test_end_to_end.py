"""End-to-end: every injected fault is caught by the triggered requirement,
with exactly the expected failing checks, using only video + audio."""

from pathlib import Path

import numpy as np
import pytest

from hmi_testbench.data_gen import EXPECTED_FAILED_CHECKS, FAULTS, generate_scenario, random_config
from hmi_testbench.requirements import load_requirements
from hmi_testbench.runner import analyze_scenario

REQUIREMENTS = load_requirements(Path(__file__).resolve().parents[1] / "config" / "requirements.yaml")
REQ_FOR_WARNING = {"brake": "REQ-BRAKE-01", "oil": "REQ-OIL-01", "seatbelt": "REQ-BELT-01", "battery": "REQ-BATT-01"}
CASES = [(fault, warning) for fault in FAULTS for warning in ("brake", "battery")] + [
    ("none", "oil"),
    ("wrong_chime", "oil"),
    ("none", "seatbelt"),
    ("delayed_chime", "seatbelt"),
]


@pytest.mark.parametrize("seed, fault, warning", [(i, *case) for i, case in enumerate(CASES)])
def test_injected_fault_is_caught_by_the_right_requirement(seed, fault, warning, visual_analyzer, tmp_path):
    rng = np.random.default_rng(1000 + seed)
    cfg = random_config(f"{warning}_{fault}", warning, fault, rng)
    outcome = analyze_scenario(generate_scenario(cfg, tmp_path), REQUIREMENTS, visual_analyzer)

    assert outcome.error is None
    [result] = outcome.results
    assert result.requirement.id == REQ_FOR_WARNING[warning]
    assert result.verdict == ("PASS" if fault == "none" else "FAIL"), result.reason
    assert set(result.failed_checks) == set(EXPECTED_FAILED_CHECKS[fault]), result.reason
    assert outcome.diagnosis_correct
    if result.latency_ms is not None:
        assert result.latency_ms == pytest.approx(cfg.latency_ms, abs=10)
