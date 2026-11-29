"""Command line interface: ``python -m hmi_testbench run --scenarios N``."""

import argparse
import time
from pathlib import Path

from hmi_testbench.plotting import plot_timeline
from hmi_testbench.report import write_report
from hmi_testbench.requirements import load_requirements
from hmi_testbench.runner import ScenarioOutcome, run_campaign, scenario_plan


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hmi_testbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="generate scenarios, evaluate requirements and write the report")
    run.add_argument("--scenarios", type=int, default=24, help="number of randomised scenarios (default: 24)")
    run.add_argument("--seed", type=int, default=42, help="random seed for the scenario plan")
    run.add_argument("--requirements", type=Path, default=Path("config/requirements.yaml"))
    run.add_argument("--data-dir", type=Path, default=Path("data/scenarios"), help="where MP4/WAV/JSON are written")
    run.add_argument("--report-dir", type=Path, default=Path("reports"))
    run.add_argument("--no-plots", action="store_true", help="skip the per-scenario timeline plots")
    return parser


def run(args: argparse.Namespace) -> int:
    if args.scenarios < 1:
        raise SystemExit("--scenarios must be >= 1")
    requirements = load_requirements(args.requirements)
    plot_dir = None if args.no_plots else args.report_dir / "plots"
    configs = scenario_plan(args.scenarios, args.seed)

    def on_outcome(i: int, o: ScenarioOutcome) -> None:
        if plot_dir is not None and o.error is None:
            plot_timeline(o, plot_dir / f"{o.scenario_id}.png")
        flag = "" if o.verdict_correct else "  <-- unexpected"
        print(f"[{i:>4}/{len(configs)}] {o.scenario_id} {o.truth['stimulus']:<22} {o.truth['fault']:<15} "
              f"{o.verdict:<5} (expected {o.truth['expected_verdict']}){flag}", flush=True)

    start = time.perf_counter()
    outcomes = run_campaign(configs, requirements, args.data_dir, on_outcome)
    wall = time.perf_counter() - start

    files, metrics = write_report(outcomes, requirements, args.report_dir, seed=args.seed, wall_time_s=wall, plot_dir=plot_dir)
    n = metrics["scenarios"]
    print(f"\n{metrics['verdict_correct']}/{n} verdicts and {metrics['diagnosis_correct']}/{n} diagnoses match "
          f"ground truth; {metrics['false_pass']} missed faults, {metrics['false_fail']} false alarms, "
          f"{metrics['errors']} errors ({wall:.1f} s).")
    print(f"Report: {files.markdown} | {files.html}")
    return 0 if metrics["verdict_correct"] == n else 1


def main(argv: list[str] | None = None) -> int:
    return run(_parser().parse_args(argv))
