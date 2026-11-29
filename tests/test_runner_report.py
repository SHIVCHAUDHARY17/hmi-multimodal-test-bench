from itertools import product
from pathlib import Path

import pytest

from hmi_testbench.cli import main
from hmi_testbench.data_gen import FAULTS, ScenarioConfig
from hmi_testbench.plotting import plot_timeline
from hmi_testbench.report import compute_metrics, write_report
from hmi_testbench.requirements import load_requirements
from hmi_testbench.runner import run_campaign, scenario_plan
from hmi_testbench.spec import WARNINGS

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = load_requirements(ROOT / "config" / "requirements.yaml")


def test_scenario_plan_covers_full_matrix_per_block():
    plan = scenario_plan(len(WARNINGS) * len(FAULTS) + 5, seed=1)
    first_block = plan[: len(WARNINGS) * len(FAULTS)]
    assert {(c.warning, c.fault) for c in first_block} == set(product(WARNINGS, FAULTS))
    assert len({c.scenario_id for c in plan}) == len(plan)
    assert [c.seed for c in scenario_plan(10, seed=1)] == [c.seed for c in plan[:10]]
    assert [c.seed for c in scenario_plan(10, seed=2)] != [c.seed for c in plan[:10]]


@pytest.fixture(scope="module")
def campaign(visual_analyzer, tmp_path_factory):
    configs = [
        ScenarioConfig("R1", "brake", latency_ms=90, seed=1),
        ScenarioConfig("R2", "oil", fault="wrong_chime", substitute="triple_mid", seed=2),
        ScenarioConfig("R3", "battery", fault="delayed_chime", latency_ms=600, seed=3),
    ]
    data_dir = tmp_path_factory.mktemp("data")
    return run_campaign(configs, REQUIREMENTS, data_dir, visual_analyzer=visual_analyzer)


def test_metrics_reflect_campaign(campaign):
    m = compute_metrics(campaign)
    assert m["scenarios"] == 3 and m["errors"] == 0
    assert m["verdict_correct"] == m["diagnosis_correct"] == 3
    assert m["symbol_correct"] == m["symbol_shown"] == 3
    assert m["chime_correct"] == 3 and m["ocr_exact"] == 3
    assert m["latency_delayed_ms"]["n"] == 1
    assert m["latency_err_ms"]["max"] < 10


def test_report_and_plots_are_written(campaign, tmp_path):
    plot_dir = tmp_path / "plots"
    for outcome in campaign:
        assert plot_timeline(outcome, plot_dir / f"{outcome.scenario_id}.png").stat().st_size > 10_000
    files, _ = write_report(campaign, REQUIREMENTS, tmp_path, settings={"Seed": "0"}, wall_time_s=1.0, plot_dir=plot_dir)
    md = files.markdown.read_text(encoding="utf-8")
    for heading in ("Summary", "Fault detection", "Requirement coverage", "Detection accuracy", "Latency", "Endurance run", "Verdicts"):
        assert f"## {heading}" in md
    assert "[R2](plots/R2.png)" in md
    assert "expected 'single_low', detected 'triple_mid'" in md
    assert (tmp_path / "latency_histogram.png").exists()
    assert '<span class="FAIL">FAIL</span>' in files.html.read_text(encoding="utf-8")


def test_cli_run_end_to_end(tmp_path, capsys):
    code = main([
        "run", "--scenarios", "2", "--seed", "3",
        "--requirements", str(ROOT / "config" / "requirements.yaml"),
        "--data-dir", str(tmp_path / "data"), "--report-dir", str(tmp_path / "reports"),
    ])
    assert code == 0
    assert "2/2 verdicts" in capsys.readouterr().out
    assert len(list((tmp_path / "reports" / "plots").glob("*.png"))) == 2
    assert len(list((tmp_path / "data").glob("*.json"))) == 2
