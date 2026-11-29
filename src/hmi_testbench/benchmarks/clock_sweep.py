"""A/V clock sweep: verdicts and latency with and without sync-marker calibration."""

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from hmi_testbench.data_gen import generate_scenario, random_config
from hmi_testbench.plotting import plot_curves
from hmi_testbench.report import Section, Table, render_markdown
from hmi_testbench.requirements import Requirement
from hmi_testbench.runner import analyze_scenario, default_visual_analyzer
from hmi_testbench.spec import WARNINGS
from hmi_testbench.visual import VisualAnalyzer

OFFSETS_MS = (-300, -200, -100, 0, 100, 200, 300)
DRIFTS_PPM = (-500, 0, 500)
SWEPT_FAULTS = ("none", "delayed_chime")


@dataclass(frozen=True)
class ClockSweepRow:
    offset_ms: float
    drift_ppm: float
    fault: str
    raw_correct: bool
    calibrated_correct: bool
    offset_err_ms: float
    drift_err_ppm: float
    raw_latency_err_ms: float | None
    calibrated_latency_err_ms: float | None


def _latency_err(outcome) -> float | None:
    measured = outcome.results[0].latency_ms if outcome.results else None
    true = outcome.truth["latency_ms"]
    return None if measured is None or true is None else abs(measured - true)


def run_clock_sweep(
    requirements: list[Requirement], data_dir: Path, seed: int = 7, visual_analyzer: VisualAnalyzer | None = None
) -> list[ClockSweepRow]:
    analyzer = visual_analyzer or default_visual_analyzer()
    rng = np.random.default_rng(seed)
    warnings = list(WARNINGS)
    rows = []
    for i, (offset, drift, fault) in enumerate(product(OFFSETS_MS, DRIFTS_PPM, SWEPT_FAULTS)):
        cfg = random_config(f"clock{i:03d}", warnings[i % len(warnings)], fault, rng)
        cfg = replace(cfg, clock_offset_ms=float(offset), clock_drift_ppm=float(drift))
        files = generate_scenario(cfg, data_dir)
        calibrated = analyze_scenario(files, requirements, analyzer, calibrate_clock=True)
        raw = analyze_scenario(files, requirements, analyzer, calibrate_clock=False)
        for outcome in (calibrated, raw):
            if outcome.error:
                raise RuntimeError(f"{cfg.scenario_id}: {outcome.error}")
        rows.append(ClockSweepRow(
            offset_ms=offset,
            drift_ppm=drift,
            fault=fault,
            raw_correct=raw.diagnosis_correct,
            calibrated_correct=calibrated.diagnosis_correct,
            offset_err_ms=abs(calibrated.clock.offset_s * 1000 - offset),
            drift_err_ppm=abs(calibrated.clock.drift_ppm - drift),
            raw_latency_err_ms=_latency_err(raw),
            calibrated_latency_err_ms=_latency_err(calibrated),
        ))
    return rows


def _pct(flags) -> float:
    flags = list(flags)
    return 100.0 * sum(flags) / len(flags)


def _mean_max(values) -> str:
    v = [x for x in values if x is not None]
    return f"{np.mean(v):.1f} / {np.max(v):.1f}" if v else "-"


def write_clock_report(rows: list[ClockSweepRow], out_dir: Path) -> Path:
    per_offset = Table(
        ["Clock offset", "Scenarios", "Correct (no calibration)", "Correct (calibrated)",
         "Latency error no cal. [ms] mean / max", "Latency error calibrated [ms] mean / max"],
        [
            [f"{off:+d} ms", str(len(group)), f"{_pct(r.raw_correct for r in group):.0f} %",
             f"{_pct(r.calibrated_correct for r in group):.0f} %",
             _mean_max(r.raw_latency_err_ms for r in group), _mean_max(r.calibrated_latency_err_ms for r in group)]
            for off in OFFSETS_MS
            for group in [[r for r in rows if r.offset_ms == off]]
        ],
    )
    estimation = Table(["Estimate", "Mean error", "Max error"], [
        ["Offset", f"{np.mean([r.offset_err_ms for r in rows]):.2f} ms", f"{np.max([r.offset_err_ms for r in rows]):.2f} ms"],
        ["Drift", f"{np.mean([r.drift_err_ppm for r in rows]):.0f} ppm", f"{np.max([r.drift_err_ppm for r in rows]):.0f} ppm"],
    ])
    overall = Table(["", "No calibration", "Calibrated"], [
        ["Correct verdict + diagnosis", f"{_pct(r.raw_correct for r in rows):.1f} %", f"{_pct(r.calibrated_correct for r in rows):.1f} %"],
    ])
    plot = plot_curves(
        list(OFFSETS_MS),
        {
            "calibrated": [_pct(r.calibrated_correct for r in rows if r.offset_ms == o) for o in OFFSETS_MS],
            "no calibration": [_pct(r.raw_correct for r in rows if r.offset_ms == o) for o in OFFSETS_MS],
        },
        xlabel="audio clock offset vs. video [ms] (drift -500 / 0 / +500 ppm pooled)",
        ylabel="correct verdicts [%]",
        out_path=out_dir / "clock_sweep.png",
    )
    sections = [
        Section("Setup", f"{len(rows)} scenarios: offsets {list(OFFSETS_MS)} ms x drifts {list(DRIFTS_PPM)} ppm x "
                f"faults {list(SWEPT_FAULTS)}, each evaluated with and without sync-marker calibration.", [overall]),
        Section("Clock estimation error", "", [estimation]),
        Section("Per offset", "", [per_offset]),
    ]
    path = out_dir / "clock_sweep.md"
    path.write_text(render_markdown("A/V clock sweep", sections) + f"\n![clock sweep]({plot.name})\n", encoding="utf-8")
    return path
