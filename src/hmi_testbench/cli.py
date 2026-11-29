"""Command line interface.

    python -m hmi_testbench run --scenarios N     test campaign + report
    python -m hmi_testbench bench clock           robustness benchmarks
"""

import argparse
import time
from pathlib import Path

from hmi_testbench.benchmarks.clock_sweep import run_clock_sweep, write_clock_report
from hmi_testbench.plotting import plot_timeline
from hmi_testbench.report import write_report
from hmi_testbench.requirements import load_requirements
from hmi_testbench.runner import ScenarioOutcome, run_campaign, scenario_plan


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hmi_testbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="generate scenarios, evaluate requirements and write the report")
    run.add_argument("--scenarios", type=int, default=24, help="number of randomised scenarios (default: 24)")
    run.add_argument("--seed", type=int, default=42, help="random seed for the scenario plan")
    run.add_argument("--requirements", type=Path, default=Path("config/requirements.yaml"))
    run.add_argument("--data-dir", type=Path, default=Path("data/scenarios"), help="where MP4/WAV/JSON are written")
    run.add_argument("--report-dir", type=Path, default=Path("reports"))
    run.add_argument("--no-plots", action="store_true", help="skip the per-scenario timeline plots")
    run.add_argument("--max-clock-offset-ms", type=float, default=300.0,
                     help="simulated audio/video clock offset, uniform in +-value (default: 300)")
    run.add_argument("--max-clock-drift-ppm", type=float, default=500.0,
                     help="simulated audio clock drift, uniform in +-value (default: 500)")
    run.add_argument("--no-calibration", action="store_true", help="assume camera and microphone clocks are identical")

    bench = sub.add_parser("bench", help="run a robustness benchmark")
    bench.add_argument("name", choices=["clock"])
    bench.add_argument("--requirements", type=Path, default=Path("config/requirements.yaml"))
    bench.add_argument("--data-dir", type=Path, default=Path("data/bench"))
    bench.add_argument("--out", type=Path, default=Path("reports/bench"))
    return parser


def run(args: argparse.Namespace) -> int:
    if args.scenarios < 1:
        raise SystemExit("--scenarios must be >= 1")
    requirements = load_requirements(args.requirements)
    plot_dir = None if args.no_plots else args.report_dir / "plots"
    configs = scenario_plan(args.scenarios, args.seed, args.max_clock_offset_ms, args.max_clock_drift_ppm)
    calibrate = not args.no_calibration

    def on_outcome(i: int, o: ScenarioOutcome) -> None:
        if plot_dir is not None and o.error is None:
            plot_timeline(o, plot_dir / f"{o.scenario_id}.png")
        flag = "" if o.verdict_correct else "  <-- unexpected"
        print(f"[{i:>4}/{len(configs)}] {o.scenario_id} {o.truth['stimulus']:<22} {o.truth['fault']:<15} "
              f"{o.verdict:<5} (expected {o.truth['expected_verdict']}){flag}", flush=True)

    start = time.perf_counter()
    outcomes = run_campaign(configs, requirements, args.data_dir, on_outcome, calibrate_clock=calibrate)
    wall = time.perf_counter() - start

    settings = {
        "Seed": str(args.seed),
        "Simulated A/V clock error": f"offset ±{args.max_clock_offset_ms:.0f} ms, drift ±{args.max_clock_drift_ppm:.0f} ppm",
        "A/V clock calibration": "on (sync flash + click)" if calibrate else "off",
    }
    files, metrics = write_report(outcomes, requirements, args.report_dir, settings=settings, wall_time_s=wall, plot_dir=plot_dir)
    n = metrics["scenarios"]
    print(f"\n{metrics['verdict_correct']}/{n} verdicts and {metrics['diagnosis_correct']}/{n} diagnoses match "
          f"ground truth; {metrics['false_pass']} missed faults, {metrics['false_fail']} false alarms, "
          f"{metrics['errors']} errors ({wall:.1f} s).")
    print(f"Report: {files.markdown} | {files.html}")
    return 0 if metrics["verdict_correct"] == n else 1


def bench(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    requirements = load_requirements(args.requirements)
    report = write_clock_report(run_clock_sweep(requirements, args.data_dir), args.out)
    print(report.read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return run(args) if args.command == "run" else bench(args)
