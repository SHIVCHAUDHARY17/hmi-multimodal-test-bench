"""Synthetic HiL scenario generation (cluster video, cabin audio, ground truth)."""

from hmi_testbench.data_gen.scenario import (
    EXPECTED_FAILED_CHECKS,
    FAULTS,
    ScenarioConfig,
    ScenarioFiles,
    generate_scenario,
    random_config,
)
from hmi_testbench.data_gen.symbols import SYMBOL_NAMES, draw_symbol, reference_templates

__all__ = [
    "EXPECTED_FAILED_CHECKS",
    "FAULTS",
    "SYMBOL_NAMES",
    "ScenarioConfig",
    "ScenarioFiles",
    "draw_symbol",
    "generate_scenario",
    "random_config",
    "reference_templates",
]
