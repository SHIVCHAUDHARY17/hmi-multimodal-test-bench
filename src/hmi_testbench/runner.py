"""Test campaign orchestration: generate scenarios, analyse them, evaluate requirements."""

import json
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import librosa
import numpy as np

from hmi_testbench.acoustic import AcousticResult, analyze_audio
from hmi_testbench.acoustic.cnn import CnnChimeClassifier
from hmi_testbench.av_clock import ClockModel, calibrate
from hmi_testbench.data_gen import FAULTS, ScenarioConfig, ScenarioFiles, generate_scenario, random_config
from hmi_testbench.data_gen.symbols import reference_templates
from hmi_testbench.events import Event
from hmi_testbench.requirements import Observation, Requirement, RequirementResult, evaluate_stimulus
from hmi_testbench.spec import LAYOUT, WARNINGS
from hmi_testbench.visual import SymbolMatcher, TextReader, VisualAnalyzer, VisualResult


@dataclass
class ScenarioOutcome:
    truth: dict
    files: ScenarioFiles
    visual: VisualResult | None = None
    acoustic: AcousticResult | None = None
    results: list[RequirementResult] = field(default_factory=list)
    clock: ClockModel = ClockModel()
    calibrated: bool = False
    chime_events: list[Event] = field(default_factory=list)  # acoustic events on the video timeline
    runtime_s: float = 0.0
    error: str | None = None

    @property
    def scenario_id(self) -> str:
        return self.truth["scenario_id"]

    @property
    def verdict(self) -> str:
        if self.error:
            return "ERROR"
        if not self.results:
            return "NO_REQ"
        return "PASS" if all(r.verdict == "PASS" for r in self.results) else "FAIL"

    @property
    def failed_checks(self) -> set[str]:
        return {c for r in self.results for c in r.failed_checks}

    @property
    def verdict_correct(self) -> bool:
        return self.verdict == self.truth["expected_verdict"]

    @property
    def diagnosis_correct(self) -> bool:
        return self.verdict_correct and self.failed_checks == set(self.truth["expected_failed_checks"])


def default_visual_analyzer(rectify: bool = True) -> VisualAnalyzer:
    return VisualAnalyzer(SymbolMatcher(reference_templates(LAYOUT.symbol_size)), TextReader(), rectify=rectify)


def scenario_plan(
    n: int, seed: int, max_clock_offset_ms: float = 0.0, max_clock_drift_ppm: float = 0.0, camera_severity: int = 0
) -> list[ScenarioConfig]:
    """``n`` randomised scenarios; every block of len(warnings) x len(faults)
    scenarios covers the full warning/fault matrix in shuffled order."""
    rng = np.random.default_rng(seed)
    combos = list(product(WARNINGS, FAULTS))
    plan: list[ScenarioConfig] = []
    while len(plan) < n:
        for idx in rng.permutation(len(combos)):
            if len(plan) == n:
                break
            warning, fault = combos[idx]
            plan.append(
                random_config(
                    f"S{len(plan) + 1:03d}", warning, fault, rng, max_clock_offset_ms, max_clock_drift_ppm, camera_severity
                )
            )
    return plan


def analyze_scenario(
    files: ScenarioFiles,
    requirements: list[Requirement],
    visual_analyzer: VisualAnalyzer,
    calibrate_clock: bool = True,
    chime_classifier: CnnChimeClassifier | None = None,
) -> ScenarioOutcome:
    """Analyse one recording. With ``calibrate_clock`` acoustic times are mapped onto the
    video timeline via the sync markers; without it both clocks are assumed identical."""
    truth = json.loads(files.truth.read_text(encoding="utf-8"))
    outcome = ScenarioOutcome(truth=truth, files=files)
    start = time.perf_counter()
    try:
        outcome.visual = visual_analyzer.analyze(files.video)
        y, sr = librosa.load(files.audio, sr=None, mono=True)
        outcome.acoustic = analyze_audio(y, int(sr), classifier=chime_classifier)
        if calibrate_clock:
            brightness = [f.brightness for f in outcome.visual.frames]
            outcome.clock, outcome.calibrated = calibrate(brightness, outcome.visual.fps, y, int(sr)), True
        outcome.chime_events = [outcome.clock.event_to_video(e) for e in outcome.acoustic.events]
        observation = Observation(outcome.visual.symbol_events, outcome.visual.text_events, outcome.chime_events)
        outcome.results = evaluate_stimulus(requirements, truth["stimulus"], observation)
    except Exception:  # a bench run must survive one broken scenario and report it
        outcome.error = traceback.format_exc(limit=3)
    outcome.runtime_s = time.perf_counter() - start
    return outcome


def run_campaign(
    configs: list[ScenarioConfig],
    requirements: list[Requirement],
    data_dir: Path,
    on_outcome: Callable[[int, ScenarioOutcome], None] | None = None,
    visual_analyzer: VisualAnalyzer | None = None,
    calibrate_clock: bool = True,
    chime_classifier: CnnChimeClassifier | None = None,
) -> list[ScenarioOutcome]:
    analyzer = visual_analyzer or default_visual_analyzer()
    outcomes = []
    for i, cfg in enumerate(configs, 1):
        outcome = analyze_scenario(
            generate_scenario(cfg, data_dir), requirements, analyzer, calibrate_clock, chime_classifier
        )
        outcomes.append(outcome)
        if on_outcome:
            on_outcome(i, outcome)
    return outcomes
